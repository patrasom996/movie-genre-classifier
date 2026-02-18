# Movie Genre Classification Tool

An automated system to classify movie genres based on plot summaries and titles. This project explores Natural Language Processing (NLP) and compares various classification algorithms to find the most accurate model.

## Performance Summary
I conducted a "Model Tournament" to identify the best algorithm for text-based classification:
* **Naive Bayes:** 55.8% (Fast baseline)
* **Logistic Regression:** 69.5%
* **Linear SVC (Winner):** **85.3% Accuracy**

## Dataset Distribution
The model was trained on a dataset of over 54,000 movies. As seen in the distribution analysis, **Drama** and **Documentary** were the most prevalent genres, providing the AI with rich context for these categories.

## Features
- **Feature Engineering:** Combined 'Movie Title' and 'Plot' to provide the tool with maximum context.
- **NLP Pipeline:** Integrated TF-IDF Vectorization with a vocabulary limit of 10,000 words.
- **Interactive Dashboard:** Built with Streamlit for real-time genre prediction.
- **Performance Analysis:** Visualized results using Seaborn bar charts and Confusion Matrices.

## Tech Stack
- **Language:** Python 3.12
- **Libraries:** Pandas, Scikit-learn, Matplotlib, Seaborn
- **Framework:** Streamlit (Deployment)

## How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/patrasom996/movie-genre-classification.git](https://github.com/patrasom996/movie-genre-classification.git)