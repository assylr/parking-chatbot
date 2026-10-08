from langchain_milvus import Milvus
from langchain_openai import OpenAIEmbeddings

from parking_chatbot.config import EMBEDDING_MODEL, MILVUS_COLLECTION, MILVUS_URI


def get_vector_store(drop_old: bool = False) -> Milvus:
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return Milvus(
        embedding_function=embeddings,
        connection_args={"uri": MILVUS_URI},
        collection_name=MILVUS_COLLECTION,
        drop_old=drop_old,
    )
