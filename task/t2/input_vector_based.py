import asyncio
from typing import Any
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from pydantic import SecretStr
from task._constants import OPENAI_API_KEY
from task.user_client import UserClient


SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about user information.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
"""

USER_PROMPT = """##RAG CONTEXT:
{context}

##USER QUESTION: 
{query}"""


def format_user_document(user: dict[str, Any]) -> str:
    #TODO:
    # Prepare context from users JSONs in the same way as in `no_grounding.py` `join_context` method (collect as one string)
    joined_content = "User:\n"
    for key, value in user.items():
        joined_content += f"  {key}: {value}\n"
    return joined_content


class UserRAG:
    def __init__(self, embeddings: OpenAIEmbeddings, llm_client: ChatOpenAI):
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.vectorstore = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        user_client = UserClient()
        all_users = user_client.get_all_users()
        documents = []
        for user in all_users:
            content = format_user_document(user)
            documents.append(Document(page_content=content, metadata={"user_id": user["id"]}))
        print(f"↗️ Creating embeddings and vectorstore for {len(documents)} documents...")
        self.vectorstore= await self._create_vectorstore_with_batching(documents)
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _create_vectorstore_with_batching(self, documents: list[Document], batch_size: int = 100):
        #TODO:
        # 1. Split all `documents` on batches (100 documents in 1 batch). We need it since Embedding models have limited context window
        # 2. Iterate through document batches and create array with tasks that will generate FAISS vector stores from documents:
        #    `FAISS.afrom_documents(batch, self.embeddings)`
        # 3. gather tasks with asyncio: `await asyncio.gather(*batch_tasks, return_exceptions=True)` as `batch_results`
        # 4. Create `final_vectorstore` variable with None value
        # 5. Iterate through `batch_results` and:
        #       - If vectorstore (iterable vectorstore from generated batch) is present:
        #           - if `final_vectorstore` is None then reference vectorstore to `final_vectorstore`
        #           - otherwise merge them: `final_vectorstore.merge_from(batch_vectorstore)`
        # 6. Make validation of the `final_vectorstore`, if None -> raise error
        # 6. Return `final_vectorstore`
        batches = [documents[i:i + batch_size] for i in range(0, len(documents), batch_size)]
        batch_tasks = []
        for batch in batches:
            batch_tasks.append(FAISS.afrom_documents(batch, self.embeddings))
        batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
        final_vectorstore = None
        for batch_vectorstore in batch_results:
            if isinstance(batch_vectorstore, FAISS):
                if final_vectorstore is None:
                    final_vectorstore = batch_vectorstore
                else:
                    final_vectorstore.merge_from(batch_vectorstore)
        if final_vectorstore is None:
            raise ValueError("Final vectorstore is None")
        return final_vectorstore

    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        #TODO:
        # 1. Make similarity search (`similarity_search_with_relevance_scores` method)
        # 2. Create `context_parts` empty array (we will collect content here)
        # 3. Iterate through retrieved relevant docs (pay attention that its tuple (doc, relevance_score)) and:
        #       - add doc page content to `context_parts` and then `print(f"Retrieved (Score: {relevance_score:.3f}): {doc.page_content}")`
        # 4. Return joined context from `context_parts` with `\n\n` spliterator (to enhance readability)
        similar_docs = self.vectorstore.similarity_search_with_relevance_scores(query, k=k)
        context_parts = []
        for doc, relevance_score in similar_docs:
            context_parts.append(doc.page_content)
            print(f"Retrieved (Score: {relevance_score:.3f}): {doc.page_content}")
        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        # TODO: Make augmentation for USER_PROMPT via `format` method
        return USER_PROMPT.format(context=context, query=query)

    def generate_answer(self, augmented_prompt: str) -> str:
        #TODO:
        # 1. Create messages array with:
        #       - SystemMessage(content=SYSTEM_PROMPT)
        #       - HumanMessage(content=augmented_prompt)
        # 2. Generate response `llm_client.invoke(messages)`
        # 3. Return response content
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=augmented_prompt)
        ]
        response = self.llm_client.invoke(messages)
        return response.content


async def main():
    embeddings = OpenAIEmbeddings(
        model='text-embedding-3-small',
        api_key=SecretStr(OPENAI_API_KEY),
        dimensions=384
    )

    llm_client = ChatOpenAI(
        temperature=0.0,
        model='gpt-5-nano',
        api_key=SecretStr(OPENAI_API_KEY)
    )

    async with UserRAG(embeddings, llm_client) as rag:
        print("Query samples:")
        print(" - I need user emails that filled with hiking and psychology")
        print(" - Who is John?")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break

            context = await rag.retrieve_context(user_question, k=10, score=0.1)
            augmented_prompt = rag.augment_prompt(user_question, context)
            answer = rag.generate_answer(augmented_prompt)
            print(answer)
            #TODO:
            # 1. Retrieve context
            # 2. Make augmentation
            # 3. Generate answer and print it


asyncio.run(main())

# The problems with Vector based Grounding approach are:
#   - In current solution we fetched all users once, prepared Vector store (Embed takes money) but we didn't play
#     around the point that new users added and deleted every 5 minutes. (Actually, it can be fixed, we can create once
#     Vector store and with new request we will fetch all the users, compare new and deleted with version in Vector
#     store and delete the data about deleted users and add new users).
#   - Limit with top_k (we can set up to 100, but what if the real number of similarity search 100+?)
#   - With some requests works not so perfectly. (Here we can play and add extra chain with LLM that will refactor the
#     user question in a way that will help for Vector search, but it is also not okay in the point that we have
#     changed original user question).
#   - Need to play with balance between top_k and score_threshold
# Benefits are:
#   - Similarity search by context
#   - Any input can be used for search
#   - Costs reduce