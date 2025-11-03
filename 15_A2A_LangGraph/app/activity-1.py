import asyncio
import shutil
import textwrap
from typing import Any, Dict, List, TypedDict, Annotated
from uuid import uuid4

import httpx
from a2a.client import A2ACardResolver, A2AClient
from a2a.types import MessageSendParams, SendMessageRequest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


SERVER_BASE_URL = "http://localhost:10000"


class ConversationState(TypedDict):
    messages: Annotated[List, add_messages]


async def _communicate_with_agent_service(
    user_query: str, server_url: str = SERVER_BASE_URL
) -> Dict[str, Any]:
    """Send a message to the A2A agent service and retrieve the response."""
    timeout_config = httpx.Timeout(60.0)
    async with httpx.AsyncClient(timeout=timeout_config) as http_client:
        card_resolver = A2ACardResolver(httpx_client=http_client, base_url=server_url)
        agent_info = await card_resolver.get_agent_card()
        a2a_client = A2AClient(httpx_client=http_client, agent_card=agent_info)

        message_data: Dict[str, Any] = {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": user_query}],
                "message_id": uuid4().hex,
            }
        }
        request = SendMessageRequest(
            id=str(uuid4()), params=MessageSendParams(**message_data)
        )
        response = await a2a_client.send_message(request)
        return response.model_dump(mode="json", exclude_none=True)


def _parse_agent_response(response_data: Dict[str, Any]) -> str:
    """Extract readable text content from A2A response structure.
    
    Attempts extraction in this order:
    1) result.parts[].root.text
    2) result.artifacts[].parts[].root.text  
    3) Deep recursive search for text fields
    """

    def _gather_text_from_parts(parts_list: Any) -> List[str]:
        """Collect text strings from a parts structure."""
        found_texts: List[str] = []
        if not isinstance(parts_list, list):
            return found_texts
        
        for part in parts_list:
            if not isinstance(part, dict):
                continue
            root_dict = part.get("root") if isinstance(part.get("root"), dict) else {}
            text_value = root_dict.get("text")
            if isinstance(text_value, str) and text_value.strip():
                found_texts.append(text_value)
        return found_texts

    # Strategy 1: Extract from root result parts
    try:
        result_parts = response_data["root"]["result"]["parts"]
        extracted = _gather_text_from_parts(result_parts)
        if extracted:
            return "\n".join(extracted).strip()
    except (KeyError, TypeError):
        pass

    # Strategy 2: Extract from artifacts
    try:
        result = response_data["root"]["result"]
        artifact_list = result.get("artifacts", [])
        if isinstance(artifact_list, list):
            all_texts: List[str] = []
            for artifact in artifact_list:
                if isinstance(artifact, dict) and "parts" in artifact:
                    all_texts.extend(_gather_text_from_parts(artifact.get("parts")))
            if all_texts:
                return "\n".join(all_texts).strip()
    except (KeyError, TypeError):
        pass

    # Strategy 3: Generic recursive extraction
    def _deep_search_for_text(data: Any, accumulator: List[str]) -> None:
        """Recursively search data structure for text content."""
        if isinstance(data, dict):
            # Check for nested root.text pattern
            if "root" in data and isinstance(data["root"], dict):
                potential_text = data["root"].get("text")
                if isinstance(potential_text, str) and potential_text.strip():
                    accumulator.append(potential_text)
            # Check for direct text field
            direct_text = data.get("text")
            if isinstance(direct_text, str) and direct_text.strip():
                accumulator.append(direct_text)
            # Recurse through all values
            for value in data.values():
                _deep_search_for_text(value, accumulator)
        elif isinstance(data, list):
            for element in data:
                _deep_search_for_text(element, accumulator)

    text_collection: List[str] = []
    _deep_search_for_text(response_data, text_collection)
    if text_collection:
        # Remove duplicates while keeping order
        unique_texts = []
        encountered = set()
        for text_item in text_collection:
            if text_item not in encountered:
                encountered.add(text_item)
                unique_texts.append(text_item)
        return "\n".join(unique_texts).strip()

    # Last resort: return string representation
    return str(response_data)


async def process_user_query(state: ConversationState) -> ConversationState:
    """Process a user query by communicating with the A2A agent service."""
    # Extract the most recent user message
    latest_user_message = None
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            latest_user_message = message.content
            break
    
    if not latest_user_message:
        latest_user_message = ""

    agent_response = await _communicate_with_agent_service(latest_user_message)
    response_content = _parse_agent_response(agent_response)
    return {"messages": [AIMessage(content=response_content)]}


def create_langgraph_workflow() -> Any:
    """Construct and compile the LangGraph workflow."""
    workflow = StateGraph(ConversationState)
    workflow.add_node("query_processor", process_user_query)
    workflow.add_edge(START, "query_processor")
    workflow.add_edge("query_processor", END)
    return workflow.compile()


async def execute_query(user_input: str) -> str:
    """Execute a query through the LangGraph workflow."""
    compiled_workflow = create_langgraph_workflow()
    final_state: ConversationState = await compiled_workflow.ainvoke({
        "messages": [HumanMessage(content=user_input)]
    })
    final_message = final_state["messages"][-1]
    return getattr(final_message, "content", str(final_message))


def _format_display_output(content: str) -> None:
    """Format and display the agent's response in a readable format."""
    try:
        terminal_width = max(60, min(120, shutil.get_terminal_size().columns))
    except Exception:
        terminal_width = 100
    
    separator = "-" * terminal_width
    title_text = " Agent Response "
    padding_size = max(0, (terminal_width - len(title_text)) // 2)
    header_line = f"{'=' * padding_size}{title_text}{'=' * (terminal_width - len(title_text) - padding_size)}"

    # Process paragraphs while maintaining structure
    paragraph_list = [para.strip() for para in content.strip().split("\n\n")]
    formatted_paragraphs: List[str] = []
    
    for paragraph in paragraph_list:
        lines_in_para = [line.rstrip() for line in paragraph.splitlines()]
        has_indentation = any(
            line.startswith("    ") or line.startswith("\t") 
            for line in lines_in_para
        )
        if has_indentation:
            # Preserve code blocks as-is
            formatted_paragraphs.append("\n".join(lines_in_para))
        else:
            # Wrap regular text
            joined_lines = " ".join(lines_in_para)
            wrapped = textwrap.fill(joined_lines, width=terminal_width)
            formatted_paragraphs.append(wrapped)
    
    formatted_body = "\n\n".join(formatted_paragraphs)
    print(f"\n{header_line}\n{separator}\n{formatted_body}\n{separator}\n")


if __name__ == "__main__":
    print("A2A LangGraph client. Type 'q' to quit.")
    exit_commands = {"q", "quit", "exit"}
    
    while True:
        try:
            user_input = input("Question> ").strip()
        except EOFError:
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in exit_commands:
            break
        
        try:
            response = asyncio.run(execute_query(user_input))
            _format_display_output(response)
        except Exception as error:
            print(f"Error: {error}\n")
