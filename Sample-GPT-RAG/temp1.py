import csv
import faiss
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
# from langchain.embeddings import EmbeddingsFactory
from langchain_community.embeddings import EmbeddingsFactory
# Load the LLAMA model and tokenizer
model_name_or_path = "llama-2-7b-chat.ggmlv3.q4_0"
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
llama_model = AutoModel.from_pretrained(model_name_or_path)

# Initialize Langchain embeddings factory
embeddings_factory = EmbeddingsFactory(model_name_or_path=model_name_or_path)

# Function to load data from CSV files
def load_data_from_csv(file_paths):
    questions = []
    answers = []
    vectors = []

    for file_path in file_paths:
        with open(file_path, "r", encoding="utf-8") as file:
            reader = csv.reader(file)
            for row in reader:
                questions.append(row[0])  # Extract questions from the first column
                answers.append(row[1])    # Extract answers from the second column
                
                # Convert question to embeddings using Langchain
                embeddings = embeddings_factory.embed_text(row[0])
                vectors.append(embeddings)  # Store the embeddings for each question

    return questions, answers, vectors

# Function to build the vector index using Faiss
def build_index(vectors):
    vectors = np.vstack(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

# Function to retrieve the most similar question using vector search
def vector_search(query, index, questions, answers):
    query_embedding = embeddings_factory.embed_text(query)
    _, idx = index.search(query_embedding.reshape(1, -1), len(questions))
    
    return [(questions[i], answers[i]) for i in idx[0]]

# Function to perform keyword search
def keyword_search(query, questions, answers):
    matching_questions = []
    matching_answers = []
    for q, a in zip(questions, answers):
        if query.lower() in q.lower():
            matching_questions.append(q)
            matching_answers.append(a)
    return matching_questions, matching_answers

# Reciprocal Rank Fusion (RRF)
def reciprocal_rank_fusion(vector_results, keyword_results, k=5):
    fused_results = list(set(vector_results[:k] + keyword_results[:k]))
    
    # Sort by reciprocal rank
    fused_results.sort(key=lambda x: 1 / (vector_results.index(x) + 1) + 1 / (keyword_results.index(x) + 1))
    
    # Select top k fused results
    fused_results = fused_results[:k]
    
    return fused_results

# Machine Learning Model for Re-ranking (Placeholder)
def re_rank_with_ml(question_answer_pairs):
    # Placeholder: Implement machine learning model for re-ranking here
    return question_answer_pairs

# Example usage
file_paths = ["file1.csv", "file2.csv"]  # List of CSV file paths
questions, answers, vectors = load_data_from_csv(file_paths)
index = build_index(vectors)

query = input("Enter your query: ")

# Vector search
vector_results = vector_search(query, index, questions, answers)

# Keyword search
keyword_results = keyword_search(query, questions, answers)

# Reciprocal Rank Fusion
fused_results = reciprocal_rank_fusion(vector_results, keyword_results)

# Re-ranking with Machine Learning Model
re_ranked_results = re_rank_with_ml(fused_results)

print("Results after Re-ranking:")
for i, (question, answer) in enumerate(re_ranked_results, start=1):
    print(f"Result {i}:")
    print("Question:", question)
    print("Answer:", answer)
    print()
