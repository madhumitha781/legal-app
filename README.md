legal sections app 

This project is a Flask-based web application that uses a Support Vector Machine (SVM) model to classify text descriptions. The model is trained on a dataset from combined.csv.

Project Structure

app.py: The main Flask application file. It loads the trained model and handles the web routes for the home page and the prediction endpoint.

train_model.py: This script is responsible for training the SVM model. It reads data from combined.csv, preprocesses the text using TfidfVectorizer, trains a SVC model, and saves the trained model to model/model.pkl.

combined.csv: The dataset containing text descriptions and their corresponding titles, used for training the model.

model/: A directory to store the serialized machine learning model file (model.pkl).

How to Run

Prerequisites

Python 3.x

The packages listed in requirements.txt . It should include Flask, scikit-learn, and pandas.

Access the application:
Open your web browser and navigate to http://127.0.0.1:5000.
Technologies Used
Flask: Web framework for building the application.

Scikit-learn: Machine learning library for the SVM model and text vectorization.

Pandas: For data manipulation and analysis.


<img width="509" height="314" alt="Screenshot (66)" src="https://github.com/user-attachments/assets/4f91e483-1c0c-4526-924a-3d681e193a48" />
<img width="491" height="306" alt="Screenshot (67)" src="https://github.com/user-attachments/assets/cfccedb2-c631-4587-8d89-8663e0860efe" />
