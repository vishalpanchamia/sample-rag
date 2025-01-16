import csv
import faiss
import torch
import numpy as np
from transformers import BertForQuestionAnswering, BertTokenizer

# Check for GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the BERT model and tokenizer
model_name = "bert-base-uncased"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForQuestionAnswering.from_pretrained(model_name)
model.to(device)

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
                answers.append((row[1], file_path))    # Extract answers from the second column, along with the file path
                
                # Convert question to tokens and generate model embeddings
                input_ids = tokenizer.encode(row[0], return_tensors="pt").to(device)
                with torch.no_grad():
                    # Generate embeddings for the input question using the BERT model
                    output = model(input_ids=input_ids)
                    embeddings = output[0].mean(dim=1).squeeze().cpu().numpy()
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
    input_ids = tokenizer.encode(query, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model(input_ids=input_ids)
        query_embedding = output[0].mean(dim=1).squeeze().cpu().numpy()
    
    _, idx = index.search(query_embedding.reshape(1, -1), len(questions))
    
    return [(questions[i], answers[i][0], answers[i][1]) for i in idx[0]]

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
file_paths = ["data/file1.csv", "data/file2.csv"]  # List of CSV file paths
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
for i, (question, answer, file_path) in enumerate(re_ranked_results, start=1):
    print(f"Result {i}:")
    print("Question:", question)
    print("Answer:", answer)
    print("From Document:", file_path)
    print()
