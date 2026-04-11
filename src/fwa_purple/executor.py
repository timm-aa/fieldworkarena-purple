"""A2A agent executor: multimodal inputs and Google ADK runner (FieldWorkArena purple)."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator
import io
import logging
import os
import tempfile
import uuid

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    FilePart,
    FileWithBytes,
    FileWithUri,
    InvalidParamsError,
    Part,
    Task,
    TextPart,
    UnsupportedOperationError,
)
from a2a.utils import new_task
from a2a.utils.errors import ServerError
import cv2
from google.adk.agents import RunConfig
from google.adk.artifacts import InMemoryArtifactService
from google.adk.events import Event
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
import numpy as np
from PIL import Image
from pydantic import ConfigDict
from pypdf import PdfReader

from fwa_purple.response_normalize import infer_output_mode, needs_repair, normalize_for_mode

logger = logging.getLogger(__name__)


class A2ARunConfig(RunConfig):
    """Custom override of ADK RunConfig to pass TaskUpdater through the event loop."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )
    current_task_updater: TaskUpdater


class PurpleExecutor(AgentExecutor):
    def __init__(self, agent):
        self.agent = agent
        self.runner = Runner(
            app_name=agent.name,
            agent=agent,
            artifact_service=InMemoryArtifactService(),
            session_service=InMemorySessionService(),
            memory_service=InMemoryMemoryService(),
        )

    def _run_agent(
        self,
        session_id: str,
        new_message: types.Content,
        task_updater: TaskUpdater,
    ) -> AsyncGenerator[Event]:
        return self.runner.run_async(
            session_id=session_id,
            user_id="self",
            new_message=new_message,
            run_config=A2ARunConfig(
                current_task_updater=task_updater,
            ),
        )

    async def _process_request(
        self,
        new_message: types.Content,
        task_text: str,
        session_id: str,
        task_updater: TaskUpdater,
    ):
        await self._upsert_session(session_id=session_id)
        output_mode = infer_output_mode(task_text)

        response_text = ""
        async for event in self._run_agent(
            session_id=session_id,
            new_message=new_message,
            task_updater=task_updater,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        response_text += part.text + "\n"
                    elif hasattr(part, "function_call"):
                        pass
                break

        response_text = normalize_for_mode(response_text, output_mode)
        if needs_repair(response_text, output_mode):
            repaired = await self._repair_response(task_text, response_text, output_mode, task_updater)
            if repaired:
                response_text = normalize_for_mode(repaired, output_mode)

        await task_updater.add_artifact(
            [Part(root=TextPart(text=response_text))],
        )
        await task_updater.complete()

    async def _repair_response(
        self,
        task_text: str,
        draft_text: str,
        output_mode: str,
        task_updater: TaskUpdater,
    ) -> str:
        """Run a lightweight second pass only when the first answer is misformatted."""
        if output_mode == "json":
            repair_instruction = (
                "Reformat the draft into exactly one valid JSON object or array. "
                "Return only JSON, with no markdown fences or commentary."
            )
        elif output_mode == "number":
            repair_instruction = (
                "Return only the single numeric answer from the draft. "
                "No words, units, punctuation, or explanation."
            )
        else:
            return draft_text

        repair_prompt = (
            f"{repair_instruction}\n\n"
            f"Original task:\n{task_text}\n\n"
            f"Draft answer:\n{draft_text}"
        )
        repair_session_id = f"repair-{uuid.uuid4().hex}"
        await self._upsert_session(session_id=repair_session_id)

        repaired_text = ""
        async for event in self._run_agent(
            session_id=repair_session_id,
            new_message=types.UserContent(parts=[types.Part(text=repair_prompt)]),
            task_updater=task_updater,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        repaired_text += part.text + "\n"
                break
        return repaired_text or draft_text

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        if context.current_task:
            task = context.current_task
        elif context.message:
            task = new_task(context.message)
        else:
            raise ServerError(error=InvalidParamsError(message="No message provided"))

        if not context.message:
            raise ServerError(error=InvalidParamsError(message="No message provided"))

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        if context.call_context:
            user_id = context.call_context.user.user_name
        else:
            user_id = "fwa_user"

        await updater.start_work()
        logger.info("====================================================")
        logger.info("[Agent] Processing task %s for user %s", task.id, user_id)
        logger.info("====================================================")
        task_text = extract_task_text(context.message.parts)
        agent_parts = convert_a2a_parts_to_agent_input(context.message.parts)
        agent_parts.append(build_output_contract(task_text))
        await self._process_request(
            types.UserContent(parts=agent_parts),
            task_text,
            task.context_id,
            updater,
        )

    async def _upsert_session(self, session_id: str):
        return await self.runner.session_service.get_session(
            app_name=self.runner.app_name, user_id="self", session_id=session_id
        ) or await self.runner.session_service.create_session(
            app_name=self.runner.app_name, user_id="self", session_id=session_id
        )

    async def cancel(self, request: RequestContext, event_queue: EventQueue) -> Task | None:
        raise ServerError(error=UnsupportedOperationError())


def convert_a2a_parts_to_agent_input(parts: list[Part]) -> list[types.Part]:
    """Convert A2A Part list to Google genai agent input parts (benchmark message order)."""
    result: list[types.Part] = []
    for part in parts:
        converted = convert_a2a_part_to_agent_input(part)
        if isinstance(converted, list):
            result.extend(converted)
        else:
            result.append(converted)
    return result


def extract_task_text(parts: list[Part]) -> str:
    """Extract the human task text for output-mode routing and repair prompts."""
    texts: list[str] = []
    for part in parts:
        unwrapped = part.root
        if isinstance(unwrapped, TextPart) and unwrapped.text:
            texts.append(unwrapped.text)
    return "\n".join(texts).strip()


def build_output_contract(task_text: str) -> types.Part:
    """Add a compact format contract tuned to the inferred benchmark output mode."""
    output_mode = infer_output_mode(task_text)
    if output_mode == "json":
        text = (
            "Output contract: return exactly one valid JSON object or array. "
            "No markdown fences, no commentary, no surrounding text."
        )
    elif output_mode == "number":
        text = (
            "Output contract: return exactly one numeric literal only. "
            "No words, units, commas, or explanation unless explicitly requested."
        )
    else:
        text = (
            "Output contract: return only the final short answer text. "
            "No preamble, no explanation, no extra sentence."
        )
    return types.Part(text=text)


def convert_a2a_part_to_agent_input(part: Part) -> types.Part | list[types.Part]:
    """Convert a single A2A Part (TextPart or FilePart) to agent input."""
    unwrapped_part = part.root
    if isinstance(unwrapped_part, TextPart):
        logger.info("Task goal:\n%s", unwrapped_part.text)
        return types.Part(text=unwrapped_part.text)
    if isinstance(unwrapped_part, FilePart):
        if isinstance(unwrapped_part.file, FileWithUri):
            raise ValueError(f"Unsupported file type: {type(unwrapped_part.file)}")
        if isinstance(unwrapped_part.file, FileWithBytes):
            file_data = unwrapped_part.file.bytes
            mime_type = unwrapped_part.file.mime_type
            file_name = unwrapped_part.file.name
            logger.info(
                "Input data: %s, size: %s bytes, mime_type: %s",
                file_name,
                len(file_data) if file_data else 0,
                mime_type,
            )

            if (mime_type and mime_type.startswith("video/")) or (
                file_name and str(file_name).endswith(".mp4")
            ):
                try:
                    logger.info("Processing video file: %s", file_name)
                    frames_parts = process_video_to_parts(file_data, str(file_name))
                    logger.info("Extracted %s parts from video", len(frames_parts))
                    return frames_parts
                except Exception as e:
                    logger.error("Error processing video: %s", e)
                    raise ValueError(f"Error processing video {file_name}: {e}") from e

            if mime_type and mime_type.startswith("image/"):
                try:
                    if isinstance(file_data, str):
                        if file_data.startswith("data:"):
                            file_data = file_data.split(",", 1)[1]
                        file_data = file_data.replace(" ", "").replace("\n", "").replace("\r", "")
                        decoded_bytes = base64.b64decode(file_data)
                    elif isinstance(file_data, bytes):
                        decoded_bytes = file_data
                    else:
                        raise ValueError(f"Unsupported file data type: {type(file_data)}")

                    image = Image.open(io.BytesIO(decoded_bytes))
                    logger.info("Opened image: mode=%s, size=%s", image.mode, image.size)

                    if image.mode in ("RGBA", "LA", "P"):
                        image = image.convert("RGB")
                        logger.info("Converted image mode to RGB")

                    with io.BytesIO() as buffer:
                        image.save(buffer, format="JPEG", quality=92, subsampling=0, optimize=True)
                        jpeg_bytes = buffer.getvalue()

                    return types.Part(
                        inline_data=types.Blob(
                            display_name=file_name,
                            data=jpeg_bytes,
                            mime_type="image/jpeg",
                        )
                    )
                except Exception as e:
                    logger.error("Error processing image: %s", e)
                    raise ValueError(f"Error processing image {file_name}: {e}") from e

            if (mime_type and mime_type == "application/pdf") or (
                file_name and str(file_name).endswith(".pdf")
            ):
                try:
                    logger.info("Processing PDF file: %s", file_name)
                    text_content = extract_pdf_text(file_data, str(file_name))
                    logger.info("Extracted %s characters from PDF", len(text_content))
                    return types.Part(text=f"Content of {file_name}:\n\n{text_content}")
                except Exception as e:
                    logger.error("Error processing PDF: %s", e)
                    raise ValueError(f"Error processing PDF {file_name}: {e}") from e

            if (mime_type and mime_type.startswith("text/")) or (
                file_name and str(file_name).endswith(".txt")
            ):
                try:
                    if isinstance(file_data, bytes):
                        text_content = file_data.decode("utf-8")
                    elif isinstance(file_data, str):
                        if file_data.startswith("data:"):
                            file_data = file_data.split(",", 1)[1]
                        decoded_bytes = base64.b64decode(file_data)
                        text_content = decoded_bytes.decode("utf-8")
                    else:
                        raise ValueError(f"Unsupported file data type: {type(file_data)}")

                    logger.info("Extracted %s characters from text file", len(text_content))
                    return types.Part(text=f"Content of {file_name}:\n\n{text_content}")
                except Exception as e:
                    logger.error("Error processing text file: %s", e)
                    raise ValueError(f"Error processing text file {file_name}: {e}") from e

            if isinstance(file_data, str):
                file_data = file_data.encode("utf-8")

            return types.Part(
                inline_data=types.Blob(
                    display_name=file_name,
                    data=file_data,
                    mime_type=mime_type,
                )
            )
        raise ValueError(f"Unsupported file type: {type(unwrapped_part.file)}")
    raise ValueError(f"Unsupported part type: {type(unwrapped_part)}")


def process_video_to_parts(
    video_data: bytes | str, file_name: str, seconds_per_frame: float = 1.0
) -> list[types.Part]:
    """Extract frames from video and return genai parts (text + images)."""
    if isinstance(video_data, str):
        if video_data.startswith("data:"):
            video_data = video_data.split(",", 1)[1]
        video_data = base64.b64decode(video_data)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_file:
        temp_file.write(video_data)
        temp_video_path = temp_file.name

    try:
        frames, actual_seconds_per_frame = extract_video_frames(temp_video_path, seconds_per_frame)
        if not frames:
            raise ValueError("No frames extracted from video")

        parts: list[types.Part] = []
        intro_text = (
            f"Video file: {file_name}\n"
            f"This video has been processed into {len(frames)} frames.\n"
            f"Each frame is sampled at approximately {actual_seconds_per_frame:.2f} second intervals.\n"
            f"The frames are provided below with their timestamps:\n"
            "You cannot see the video directly, so you MUST use these frames to analyze the video content."
        )
        parts.append(types.Part(text=intro_text))

        for i, frame_data in enumerate(frames):
            timestamp = seconds_to_hhmmss(i * actual_seconds_per_frame)
            parts.append(types.Part(text=f"Frame at timestamp: {timestamp}"))
            parts.append(
                types.Part(
                    inline_data=types.Blob(
                        display_name=f"{file_name}_frame_{i}",
                        data=frame_data,
                        mime_type="image/jpeg",
                    )
                )
            )

        return parts
    finally:
        try:
            os.unlink(temp_video_path)
        except OSError:
            pass


def extract_video_frames(
    video_path: str, seconds_per_frame: float = 1.0, max_frames: int = 36
) -> tuple[list[bytes], float]:
    """Extract JPEG frames from video file."""
    frames: list[bytes] = []
    video = cv2.VideoCapture(video_path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(video.get(cv2.CAP_PROP_FPS) or 0.0)

    spf = float(seconds_per_frame)
    frames_to_skip = max(1, int(fps * spf)) if fps > 0 else 1
    curr_frame = 0

    if fps > 0 and frames_to_skip < total_frames / max(max_frames - 1, 1):
        frames_to_skip = int(total_frames / max(max_frames - 1, 1))

    while curr_frame < total_frames and len(frames) < max_frames:
        video.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)
        success, frame = video.read()
        if not success:
            break

        frame_bytes = frame_to_jpeg_bytes(frame)
        frames.append(frame_bytes)
        curr_frame += frames_to_skip

    actual_seconds_per_frame = frames_to_skip / fps if fps > 0 else float(seconds_per_frame)
    video.release()

    return frames, actual_seconds_per_frame


def extract_pdf_text(pdf_data: bytes | str, _file_name: str) -> str:
    """Extract text from PDF bytes or base64 string."""
    if isinstance(pdf_data, str):
        if pdf_data.startswith("data:"):
            pdf_data = pdf_data.split(",", 1)[1]
        pdf_data = base64.b64decode(pdf_data)

    pdf_file = io.BytesIO(pdf_data)
    reader = PdfReader(pdf_file)

    text = ""
    for page_num, page in enumerate(reader.pages, 1):
        page_text = page.extract_text()
        if page_text:
            text += f"--- Page {page_num} ---\n{page_text}\n\n"

    return text.strip()


def frame_to_jpeg_bytes(frame: np.ndarray) -> bytes:
    """Encode OpenCV BGR frame as JPEG bytes."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)

    if image.mode in ("RGBA", "LA"):
        image = image.convert("RGB")

    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=92, subsampling=0, optimize=True)
        return buffer.getvalue()


def seconds_to_hhmmss(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
