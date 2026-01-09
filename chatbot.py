from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# FAQ data
faqs = {
    "What is CodeAlpha?": "CodeAlpha is an internship platform offering technical projects.",
    "What skills will I learn?": "You will learn Python, AI basics, and project development.",
    "How long is the internship?": "The internship usually lasts 1 to 2 months.",
    "Is this internship free?": "Yes, CodeAlpha internships are free.",
    "Will I get a certificate?": "Yes, after completing the required tasks you get a certificate."
}

questions = list(faqs.keys())
answers = list(faqs.values())

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

print("FAQ Chatbot (Type 'exit' to stop)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    user_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vector, question_vectors)
    best_match = similarity.argmax()

    print("Chatbot:", answers[best_match])