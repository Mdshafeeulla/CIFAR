# CIFAR-10 Image Classifier

This project is a Streamlit web application that uses a pre-trained PyTorch model to classify images into one of the 10 CIFAR-10 categories.

## Categories

The model can classify images into the following 10 categories:
- plane
- car
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

## Setup

To run this application, you need to have Python installed. You can then install the necessary dependencies using pip:

```bash
pip install -r requirements.txt
```

## How to Run

1. Make sure you have installed all the dependencies from `requirements.txt`.
2. Run the Streamlit application using the following command:

```bash
streamlit run app.py
```

3. The application will open in your web browser. You can then upload an image to see the model's prediction.

## Project Structure

- `app.py`: The main Streamlit application script.
- `CIFAR10-CNN-Model.pt`: The pre-trained PyTorch model file.
- `requirements.txt`: A list of Python packages required to run the application.
- `CIFAR.ipynb`: The Jupyter notebook used to train the model.
- `README.md`: This file.
