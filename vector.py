from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

#read csv with model we use
df = pd.read_csv("realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

#where we store database, if no db exists create new one
db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

#if we do need to add documents
if add_documents:
    documents = []
    ids = []

    #iterate through all the rows
    for i, row in df.iterrows():
        #create individual documents, add to documenst lists and add to vector store
        document = Document(
            #page content is what we will be vectorizing and looking up
            #include important info that you will querying based off of
            page_content=row["Title"] + " " + row["Review"],
            #metadata is just additional data we will be grabbing along the way but wont be querying based of metadata
            metadata={"rating": row["Rating"], "date": row["Date"]},
            #index of value in row
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)

    #now add to vector store, create first
    vector_store = Chroma(
        collection_name="restaurant_reviews",
        persist_directory = db_location,
        embedding_function=embeddings
    )

    if add_documents:
        vector_store.add_documents(documents=documents, ids=ids)

    #now we connect vector store with llm
    retriever = vector_store.as_retriever(
        #looks up 5 relevant reviews
        search_kwargs={"k": 5}
    )
