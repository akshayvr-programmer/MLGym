from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


app = FastAPI()

# Mock database
algorithms = {
    "knn": {
        "difficulty": "Easy",
        "type": "Classification"
    },
    "decision-tree": {
        "difficulty": "Easy",
        "type": "Classification"
    },
    "linear-regression": {
        "difficulty": "Easy",
        "type": "Regression"
    }
}

datasets = {
    "iris": {
        "samples": 150,
        "features": 4
    },
    "wine": {
        "samples": 178,
        "features": 13
    },
    "breast-cancer": {
        "samples": 569,
        "features": 30
    }
}

papers = {
    "attention-is-all-you-need": {
        "year": 2017,
        "authors": [
            "Ashish Vaswani",
            "Noam Shazeer",
            "Niki Parmar"
        ]
    },
    "resnet": {
        "year": 2015,
        "authors": [
            "Kaiming He",
            "Xiangyu Zhang"
        ]
    }
}


@app.get("/")
def root():
    return {"message": "Welcome to MLGym"}


@app.get("/algorithms/{algorithm_name}")
def get_algorithm(algorithm_name: str):
    if algorithm_name not in algorithms:
        raise HTTPException(
            status_code=404,
            detail="Algorithm not found"
        )
    

    return algorithms[algorithm_name]


@app.get("/datasets/{dataset_name}")
def get_dataset(dataset_name: str):
    if dataset_name not in datasets:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    return datasets[dataset_name]


@app.get("/papers/{paper_name}")
def get_paper(paper_name: str):
    if paper_name not in papers:
        raise HTTPException(
            status_code=404,
            detail="Paper not found"
        )

    return papers[paper_name]

@app.get("/knn")

def train_knn(k:int = 5, samples: int = 300, noise:float = 0.2):
    return {"k":k, "samples": samples, "noise": noise}

class KNNRequest(BaseModel):
    k : int = Field(gt=0, le=100)

    samples  : int = Field(gt=50, le=5000)

    noise : float = Field(ge=0.0, le=1.0)


@app.post("/knn/train")
def train_knn(request: KNNRequest):

    X, y = make_moons(n_samples=request.sameples, noise=request.noise, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=0.42)

    