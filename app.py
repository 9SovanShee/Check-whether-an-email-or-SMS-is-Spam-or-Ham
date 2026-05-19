
# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Initialize
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))
punctuation_marks = string.punctuation

# Load trained files
vectorizer = pickle.load(open('vectorizer1.pkl', 'rb'))
model = pickle.load(open('model1.pkl', 'rb'))

# Streamlit UI
st.title("Email\Text Spam Classifier")
st.write("Check whether an email or SMS is Spam or Ham.")

# Text preprocessing function
def transform_text(text):

    # Convert to lowercase
    text = text.lower()

    # Tokenization
    words = nltk.word_tokenize(text)

    # Remove punctuation and special characters
    filtered_words = []

    for word in words:
        if word.isalnum():
            filtered_words.append(word)

    # Remove stopwords
    cleaned_words = []

    for word in filtered_words:
        if word not in stop_words and word not in punctuation_marks:
            cleaned_words.append(word)

    # Stemming
    stemmed_words = []

    for word in cleaned_words:
        stemmed_words.append(ps.stem(word))

    return " ".join(stemmed_words)

# User input
input_sms = st.text_area("Enter your message")

# Prediction button
if st.button("Predict"):

    # Preprocess text
    transformed_sms = transform_text(input_sms)

    # Vectorization
    vector_input = vectorizer.transform([transformed_sms])

    # Prediction
    prediction = model.predict(vector_input)[0]

    # Output
    if prediction == 1:
        st.error(" Spam Message")
    else:
        st.success(" Ham Message")
