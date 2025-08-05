import os
import json
import datetime
import csv
import nltk
import ssl
import streamlit as st
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Set page config for better performance
st.set_page_config(
    page_title="Intent-BOT",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

ssl._create_default_https_context = ssl._create_unverified_context
nltk.data.path.append(os.path.abspath("nltk_data"))
nltk.download('punkt', quiet=True)

# Cache the model training for better performance
@st.cache_data
def load_and_train_model():
    """Load intents and train the model. This will be cached for better performance."""
    # Load intents from the JSON file
    file_path = os.path.abspath("./intents.json")
    try:
        with open(file_path, "r", encoding='utf-8') as file:
            intents = json.load(file)
        print(f"Successfully loaded {len(intents)} intents from {file_path}")
    except Exception as e:
        print(f"Error loading intents: {e}")
        # Fallback to basic intents if file can't be loaded
        intents = [
            {
                "tag": "greeting",
                "patterns": ["Hi", "Hello", "Hey"],
                "responses": ["Hello! How can I help you with AI and ML topics?"]
            }
        ]

    # Create the vectorizer and classifier with improved parameters
    vectorizer = TfidfVectorizer(
        max_features=20000,  # Increased vocabulary size
        ngram_range=(1, 3),  # Use unigrams, bigrams, and trigrams
        lowercase=True,
        stop_words='english',  # Remove common English stop words
        min_df=1,  # Minimum document frequency
        max_df=0.95,  # Maximum document frequency
        sublinear_tf=True  # Apply sublinear scaling
    )
    clf = LogisticRegression(
        random_state=42, 
        max_iter=20000,  # Increased iterations
        C=10.0,  # Increased regularization strength
        solver='liblinear',  # Good for small datasets
        multi_class='ovr'  # One-vs-rest for multi-class
    )

    # Preprocess the data
    tags = []
    patterns = []
    for intent in intents:
        for pattern in intent['patterns']:
            tags.append(intent['tag'])
            patterns.append(pattern.lower().strip())  # Ensure lowercase and stripped

    print(f"Training on {len(patterns)} patterns across {len(set(tags))} unique tags")

    # training the model
    x = vectorizer.fit_transform(patterns)
    y = tags
    clf.fit(x, y)

    print(f"Model trained successfully. Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Feature matrix shape: {x.shape}")
    
    return intents, vectorizer, clf

# Load and train the model (cached)
intents, vectorizer, clf = load_and_train_model()

def chatbot(input_text):
    """Generate chatbot response with improved confidence scoring."""
    # Preprocess input text
    input_text = input_text.strip().lower()
    
    # Transform input using trained vectorizer
    input_vector = vectorizer.transform([input_text])
    
    # Get prediction probabilities
    probabilities = clf.predict_proba(input_vector)[0]
    max_prob = max(probabilities)
    
    # Get predicted tag
    tag = clf.predict(input_vector)[0]
    
    # If confidence is too low, return a default response (lowered threshold)
    if max_prob < 0.1:
        return "I'm not sure I understand that specific question. Could you try rephrasing it? I'm specialized in AI, ML, NLP, and data science topics. You can ask me about concepts like neural networks, transformers, machine learning algorithms, or data preprocessing."
    
    # Find matching intent and return response
    for intent in intents:
        if intent['tag'] == tag:
            response = random.choice(intent['responses'])
            return response
    
    return "I'm sorry, I couldn't find an appropriate response. Please try asking about AI, machine learning, or data science topics."
        
counter = 0

def main():
    global counter
    st.title("🤖 Intent-BOT")
    st.markdown("### Your AI Assistant for Machine Learning & Data Science")
    
    # Sidebar
    st.sidebar.title("🔧 Navigation")
    st.sidebar.markdown("**Specialized in AI, ML, NLP & Data Science**")
    st.sidebar.markdown("---")
    
    # Create a sidebar menu with options
    menu = ["💬 Chat", "📊 Conversation History", "ℹ️ About"]
    choice = st.sidebar.selectbox("Select an option:", menu)

    # Chat Menu (renamed from Home)
    if choice == "💬 Chat":
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.write("**Welcome to Intent-BOT!** 🤖")
            st.write("I'm your specialized AI assistant for Artificial Intelligence, Machine Learning, Natural Language Processing, and Data Science.")
        
        with col2:
            st.info("💡 **Quick Tips:**\n- Ask about ML algorithms\n- Learn about neural networks\n- Explore NLP concepts\n- Understand data science")
        
        st.markdown("---")
        
        # Sample questions in a more compact format
        with st.expander("🔍 Sample Questions You Can Ask"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("• What is machine learning?")
                st.markdown("• Explain neural networks")
                st.markdown("• How does NLP work?")
            with col2:
                st.markdown("• What are transformers in AI?")
                st.markdown("• Tell me about deep learning")
                st.markdown("• What is computer vision?")

        # Check if the chat_log.csv file exists, and if not, create it with column names
        if not os.path.exists('chat_log.csv'):
            with open('chat_log.csv', 'w', newline='', encoding='utf-8') as csvfile:
                csv_writer = csv.writer(csvfile)
                csv_writer.writerow(['User Input', 'Chatbot Response', 'Timestamp'])

        counter += 1
        
        # Chat interface
        st.markdown("### 💬 Chat with Intent-BOT")
        user_input = st.text_input("🗣️ Ask me anything about AI, ML, NLP, or Data Science:", 
                                  key=f"user_input_{counter}", 
                                  placeholder="e.g., What are transformers in AI?")

        if user_input:
            with st.spinner('🤔 Thinking...'):
                # Convert the user input to a string
                user_input_str = str(user_input)

                response = chatbot(user_input)
                
                # Display response with better formatting
                st.markdown("### 🤖 Intent-BOT:")
                st.success(response)

                # Get the current timestamp
                timestamp = datetime.datetime.now().strftime(f"%Y-%m-%d %H:%M:%S")

                # Save the user input and chatbot response to the chat_log.csv file
                with open('chat_log.csv', 'a', newline='', encoding='utf-8') as csvfile:
                    csv_writer = csv.writer(csvfile)
                    csv_writer.writerow([user_input_str, response, timestamp])

                if response.lower() in ['goodbye', 'bye']:
                    st.balloons()
                    st.write("Thank you for chatting with me. Have a great day!")
                    st.stop()

    # Conversation History Menu
    elif choice == "📊 Conversation History":
        # Display the conversation history in a collapsible expander
        st.header("📊 Conversation History")
        
        if os.path.exists('chat_log.csv'):
            try:
                with open('chat_log.csv', 'r', encoding='utf-8') as csvfile:
                    csv_reader = csv.reader(csvfile)
                    next(csv_reader)  # Skip the header row
                    conversations = list(csv_reader)
                    
                if conversations:
                    st.write(f"**Total conversations:** {len(conversations)}")
                    st.markdown("---")
                    
                    # Display conversations in reverse order (newest first)
                    for i, row in enumerate(reversed(conversations[-10:])):  # Show last 10 conversations
                        with st.expander(f"💬 Conversation {len(conversations)-i}: {row[2]}"):
                            st.markdown(f"**🗣️ You:** {row[0]}")
                            st.markdown(f"**🤖 Intent-BOT:** {row[1]}")
                else:
                    st.info("No conversation history found. Start chatting to see your history here!")
            except Exception as e:
                st.error(f"Error reading conversation history: {e}")
        else:
            st.info("No conversation history found. Start chatting to see your history here!")

    elif choice == "ℹ️ About":
        st.write("## About Intent-BOT")
        st.write("This advanced chatbot is specifically designed to assist with Artificial Intelligence, Machine Learning, Natural Language Processing, and Data Science topics.")

        st.subheader("🎯 Project Overview:")
        st.write("""
        Intent-BOT combines state-of-the-art NLP techniques with comprehensive AI/ML knowledge:
        1. **Advanced NLP Processing**: Uses TF-IDF vectorization with n-grams and optimized Logistic Regression
        2. **Comprehensive AI Knowledge**: Extensive training data covering AI, ML, NLP, Computer Vision, and Data Science
        3. **Intelligent Response System**: Confidence-based responses with fallback mechanisms
        4. **User-Friendly Interface**: Built with Streamlit for interactive web-based conversations
        """)

        st.subheader("🧠 Knowledge Areas:")
        st.write("""
        - **Machine Learning**: Supervised, Unsupervised, and Reinforcement Learning
        - **Deep Learning**: Neural Networks, CNNs, RNNs, Transformers
        - **Natural Language Processing**: Text analysis, language models, sentiment analysis
        - **Computer Vision**: Image recognition, object detection, medical imaging
        - **Data Science**: Data preprocessing, feature engineering, model evaluation
        - **AI Ethics**: Responsible AI, bias detection, fairness in algorithms
        - **MLOps**: Model deployment, monitoring, and production systems
        """)

        st.subheader("🛠️ Technical Features:")
        st.write("""
        - **Enhanced TF-IDF Vectorization**: Improved text representation with n-grams
        - **Confidence Scoring**: Responses only when the model is confident
        - **Extensive Intent Database**: 25+ specialized AI/ML intent categories
        - **Conversation History**: Track and review your learning journey
        - **Responsive Design**: Works seamlessly across different devices
        """)

        st.subheader("🚀 How to Use:")
        st.write("""
        1. Type your AI/ML related question in the text box
        2. Press Enter to get a detailed, expert-level response
        3. Explore different topics to expand your knowledge
        4. Check conversation history to review past discussions
        """)

        st.subheader("💡 Future Enhancements:")
        st.write("""
        Intent-BOT represents the foundation for more advanced AI applications including:
        - Integration with large language models (GPT, BERT)
        - Real-time learning and adaptation
        - Multi-modal capabilities (text, images, code)
        - Personalized learning paths
        - Integration with ML development workflows
        """)

if __name__ == '__main__':
    main()
