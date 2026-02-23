import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Movie Genre Predictor", page_icon="🎬")

st.title("Movie Genre Classifier")
st.write("This tool reads a movie plot and predicts its genre using a Support Vector Machine.")

@st.cache_resource
def load_and_train_model():
    try:
        df = pd.read_csv("train.csv")
        df['title'] = df['title'].fillna("")
        df['description'] = df['description'].fillna("")
        df['combined_text'] = df['title'] + " " + df['description']
        
        model = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english', max_features=10000)),
            ('clf', LinearSVC(dual='auto', max_iter=1000))
        ])
        
        model.fit(df['combined_text'], df['genre'])
        return model, df
    except FileNotFoundError:
        return None, None

model, df = load_and_train_model()

if model is None:
    st.error("Error: Could not find 'train.csv'. Please make sure the dataset is in the same folder.")
else:
    
    st.sidebar.header("Dataset Stats")
    st.sidebar.write(f"Total Movies: {len(df)}")

    st.sidebar.subheader("Top Genres")
    top_genres = df['genre'].value_counts().head(10)
    
    fig, ax = plt.subplots()
    sns.barplot(x=top_genres.values, y=top_genres.index, hue=top_genres.index, legend=False, palette='viridis', ax=ax)
    ax.set_xlabel("Count")
    st.sidebar.pyplot(fig)
      
    st.subheader("Try it yourself!")
        
    col1, col2 = st.columns(2)
    with col1:
        user_title = st.text_input("Movie Title", "Inception")
    with col2:
        user_plot = st.text_area("Movie Plot", "A thief who steals corporate secrets through the use of dream-sharing technology...")
            
    if st.button("Predict Genre"):
        if user_plot:
            full_text = user_title + " " + user_plot
            prediction = model.predict([full_text])[0]
            st.success(f"The tool predicts this movie is: **{prediction.upper()}**")
        else:
            st.warning("Please enter a movie plot first!")

    if st.checkbox("Show Raw Training Data"):
        st.write(df.head(10))