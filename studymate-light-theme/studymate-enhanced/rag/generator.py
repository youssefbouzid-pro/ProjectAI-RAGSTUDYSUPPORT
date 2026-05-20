import os
from langchain_groq import ChatGroq

def get_llm():
    return ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant"
    )

def generate_answer(llm, retriever, question):
    docs = retriever.invoke(question)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
    You are an academic assistant.

    Answer ONLY using the following context:

    Context:
    {context}

    Question:
    {question}

    If the answer does not exist in the context, say:
    'The answer is not available in the documents.'
    """

    response = llm.invoke(prompt)

    return response.content, docs