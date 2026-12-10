"""Approval decision events under Temporal: a workflow-level approval and denial, live and on replay.

The agent's one tool requires approval, and an inline `HandleDeferredToolCalls` handler answers it, so a
single workflow run both asks and resolves. The tests pin where the `pydantic_ai.tool.approval_decision`
event lands for an approved call (its `execute_tool` span) and for a denied call (the run's span, the call
getting no span of its own), and that replaying the workflow's history records neither decision again:
the project's own spans avoid that by never ending a span that covered only replayed work (see
`pydantic_ai._durable_replay`), and a decision event recorded on such a span must share that fate.
"""

from __future__ import annotations

import sys
import uuid
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    DeferredToolResults,
    ModelMessage,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.capabilities import HandleDeferredToolCalls, Instrumentation
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings

try:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.worker import Replayer, Worker
    from temporalio.worker.workflow_sandbox import UnsandboxedWorkflowRunner

    from pydantic_ai.durable_exec.temporal import AgentPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

with workflow.unsafe.imports_passed_through():
    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE

pytestmark = [pytest.mark.xdist_group(name='temporal-approval-decisions')]

DECISION_EVENT = 'pydantic_ai.tool.approval_decision'

executed: list[str] = []
"""The tool calls that actually ran, across the workflow's activities (in-process under the test worker)."""


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('delete_file', {'path': 'a.txt'}, tool_call_id='call-1')])
    return ModelResponse(parts=[TextPart('done')])


def _delete_file(path: str) -> str:
    executed.append(path)
    return f'deleted {path}'


def _approve_all(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
    return requests.build_results(approve_all=True)


def _deny_all(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
    return requests.build_results(approvals={call.tool_call_id: False for call in requests.approvals})


def _decision_events(exporter: InMemorySpanExporter) -> list[tuple[str, dict[str, Any]]]:
    """The approval decision events on the exported spans: `(span name, event attributes)`."""
    return [
        (span.name, dict(event.attributes or {}))
        for span in exporter.get_finished_spans()
        for event in span.events
        if event.name == DECISION_EVENT
    ]


def _agent(name: str, handler: Any) -> tuple[Agent[None, str | DeferredToolRequests], InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    agent = Agent(
        FunctionModel(_model),
        name=name,
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[
            TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
            Instrumentation(settings=InstrumentationSettings(tracer_provider=tracer_provider)),
            HandleDeferredToolCalls(handler),
        ],
    )
    agent.tool_plain(requires_approval=True)(_delete_file)
    return agent, exporter


approval_agent, approval_exporter = _agent('approval_decision_agent', _approve_all)
denial_agent, denial_exporter = _agent('denial_decision_agent', _deny_all)


@workflow.defn
class ApprovalDecisionWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await approval_agent.run(prompt)
        return result.output if isinstance(result.output, str) else 'deferred'


@workflow.defn
class DenialDecisionWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await denial_agent.run(prompt)
        return result.output if isinstance(result.output, str) else 'deferred'


async def _run_and_replay(
    client: Client,
    workflow_type: type[ApprovalDecisionWorkflow] | type[DenialDecisionWorkflow],
    agent: Agent[None, str | DeferredToolRequests],
    exporter: InMemorySpanExporter,
) -> tuple[str, list[tuple[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]]]:
    """Run the workflow live, then replay its history; the decision events exported in each phase."""
    workflow_id = f'{workflow_type.__name__}-{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[workflow_type],
        plugins=[AgentPlugin(agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        output = await client.execute_workflow(
            workflow_type.run,
            args=['delete a.txt'],
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        history = await client.get_workflow_handle(workflow_id).fetch_history()
    live_events = _decision_events(exporter)

    exporter.clear()
    replayer = Replayer(
        workflows=[workflow_type],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    )
    await replayer.replay_workflow(history)
    replay_events = _decision_events(exporter)
    return output, live_events, replay_events


async def test_approved_call_records_one_decision_event_live_and_none_on_replay(client: Client) -> None:
    """An approved call's decision is recorded once, on its `execute_tool` span, and not again on replay."""
    executed.clear()
    output, live_events, replay_events = await _run_and_replay(
        client, ApprovalDecisionWorkflow, approval_agent, approval_exporter
    )
    assert output == 'done'
    assert executed == ['a.txt']
    assert live_events == [
        (
            'execute_tool delete_file',
            {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'delete_file', 'approved': True},
        )
    ]
    assert replay_events == []


async def test_denied_call_records_one_decision_event_live_and_none_on_replay(client: Client) -> None:
    """A denied call's decision is recorded once, on the run's span, and not again on replay.

    The denied call gets no `execute_tool` span of its own, live or on replay.
    """
    executed.clear()
    output, live_events, replay_events = await _run_and_replay(
        client, DenialDecisionWorkflow, denial_agent, denial_exporter
    )
    assert output == 'done'
    assert executed == []
    assert live_events == [
        (
            'invoke_agent denial_decision_agent',
            {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'delete_file', 'approved': False},
        )
    ]
    assert [
        span.name
        for span in denial_exporter.get_finished_spans()
        if (span.attributes or {}).get('gen_ai.operation.name') == 'execute_tool'
    ] == []
    assert replay_events == []
