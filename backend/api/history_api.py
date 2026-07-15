from fastapi import APIRouter

router = APIRouter()

history = []


@router.get("/history")
def get_history():

    return history


@router.post("/history/add")
def add_history(data: dict):

    history.append(data)

    return {
        "message": "saved"
    }