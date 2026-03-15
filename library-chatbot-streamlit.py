import os
import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate


st.set_page_config(page_title="Library Assistant Chatbot", page_icon="📚")

st.title("📚 Panjab University Library Assistant Chatbot")
st.write("Ask questions about the library knowledge base.")


# Load API key from file
# with open("demokey.txt", "r", encoding="utf-8") as f:
#    os.environ["OPENAI_API_KEY"] = f.read().strip()
os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

@st.cache_resource
def build_qa_chain():

    loader = TextLoader("library_knowledge.txt", encoding="utf-8")
    documents = loader.load()

    splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(docs, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        """
        Answer the question based only on the following context.

        Context:
        {context}

        Question:
        {input}
        """
    )

    doc_chain = create_stuff_documents_chain(llm, prompt)

    qa_chain = create_retrieval_chain(retriever, doc_chain)

    return qa_chain


qa_chain = build_qa_chain()

query = st.text_input("Enter your question:")

if query:

    result = qa_chain.invoke({"input": query})

    st.subheader("Answer")
    st.write(result["answer"])

    with st.expander("Retrieved Source Chunks"):

        for i, doc in enumerate(result["context"], start=1):

            st.markdown(f"**Source {i}:**")
            st.write(doc.page_content)