#!/usr/bin/env python3
"""FastAPI server for Polish text summarization with streaming."""

import asyncio
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, TextIteratorStreamer
from threading import Thread
import torch

app = FastAPI(title="Polish Text Summarizer")

print("Loading model from Hugging Face...")
MODEL_ID = "PiotrWarzachowski/polish-text-summarizer"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)



if torch.cuda.is_available():
    model = model.cuda()
    print("Using CUDA GPU")
elif torch.backends.mps.is_available():
    model = model.to("mps")
    print("Using Apple Silicon GPU")
else:
    print("Using CPU")

model.eval()
print("Model loaded!")


class SummarizeRequest(BaseModel):
    text: str


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.post("/api/summarize/stream")
async def summarize_stream(request: SummarizeRequest):
    """Streaming summarization endpoint using Server-Sent Events."""

    async def generate():
        inputs = tokenizer(
            request.text,
            max_length=512,
            truncation=True,
            return_tensors="pt",
        )

        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)

        generation_kwargs = dict(
            **inputs,
            max_length=512,
            min_length=100,
            num_beams=1,  # Greedy for streaming
            do_sample=False,
            streamer=streamer,
        )

        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        for text in streamer:
            if text:
                yield f"data: {text}\n\n"
                await asyncio.sleep(0)

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
