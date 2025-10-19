import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import time
import numpy as np

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_embedding, openai_complete_if_cache

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM
#from pyinstrument import Profiler

async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    max_tokens = kwargs.pop("max_tokens", None)
    if max_tokens:
        kwargs["max_completion_tokens"] = max_tokens
    return await openai_complete_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        **kwargs,
    )


async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts,
        model=EMB_MODEL,
        api_key=EMB_API_KEY,
        base_url=EMB_BASE_URL,
    )


def insert_texts_with_retry(rag, texts, retries=3, delay=5):
    for _ in range(retries):
        try:
            rag.insert(texts)
            return
        except Exception as e:
            print(
                f"Error occurred during insertion: {e}. Retrying in {delay} seconds..."
            )
            time.sleep(delay)
    raise RuntimeError("Failed to insert texts after multiple retries.")


if __name__ == "__main__":
    #profiler = Profiler()
    #profiler.start()
    data_name = "ochrona_zwierzat"
    WORKING_DIR = Path("caches") / data_name
    WORKING_DIR.mkdir(parents=True, exist_ok=True)
    rag = HyperRAG(
        working_dir=WORKING_DIR,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
    )

    # read the text file
    """
    mock_data_file_path = Path("examples/akwa.md")
    with open(mock_data_file_path, "r", encoding="utf-8") as file:
        texts = file.read()

    # Insert the text into the RAG
    insert_texts_with_retry(rag, texts)
    """
    q = """
    Na podstawie przepisów prawnych które znasz, opisz dokładnie jak powinien wyglądać proces rejestracji przez przedsiębiorcę enklawy akwakultury.
    Podaj na podstawie jakich przepisów prawnych opracowałeś odpowiedź.
    Odpowiedz po polsku.
    """
    # Perform different types of queries and handle potential errors
    """
    try:
        print("\n\n\nPerforming Naive RAG...")
        print(
            rag.query(
                q,
                param=QueryParam(mode="naive")
            )
        )
    except Exception as e:
        print(f"Error performing naive-rag search: {e}")
    """
    try:
        print("\n\n\nPerforming Hyper-RAG...")
        print(
            rag.query(
                q,
                param=QueryParam(mode="hyper")
            )
        )
    except Exception as e:
        print(f"Error performing hyper-rag search: {e}")
        import traceback
        exc_type, exc_val, exc_tb = sys.exc_info()
        traceback.print_exception(exc_type, exc_val, exc_tb)

    """
    try:
        print("\n\n\nPerforming Hyper-RAG-Lite...")
        print(
            rag.query(
                q,
                param=QueryParam(mode="hyper-lite"),
            )
        )
    except Exception as e:
        print(f"Error performing hyper-rag-lite search: {e}")
    """

    #profiler.stop()
    #profiler.write_html(WORKING_DIR / "profiler.html", timeline=True, show_all=True)
