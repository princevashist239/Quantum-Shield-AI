from fastapi import APIRouter
from fastapi import HTTPException
from pydantic import BaseModel

from passlib.context import CryptContext
from jose import jwt
from datetime import datetime
from datetime import timedelta

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)

SECRET_KEY = "deepshield_secret_key"

ALGORITHM = "HS256"

ACCESS_TOKEN_EXPIRE_MINUTES = 60

pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto"
)

fake_db = {}

# ---------------------
# Request Models
# ---------------------

class UserRegister(BaseModel):

    username: str
    email: str
    password: str


class UserLogin(BaseModel):

    username: str
    password: str


# ---------------------
# Password Functions
# ---------------------

def hash_password(password):

    return pwd_context.hash(password)


def verify_password(
    plain_password,
    hashed_password
):

    return pwd_context.verify(
        plain_password,
        hashed_password
    )


# ---------------------
# JWT Token
# ---------------------

def create_access_token(
    data: dict
):

    expire = datetime.utcnow() + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = data.copy()

    payload.update({
        "exp": expire
    })

    token = jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM
    )

    return token


# ---------------------
# Register
# ---------------------

@router.post("/register")
def register(
    user: UserRegister
):

    if user.username in fake_db:

        raise HTTPException(
            status_code=400,
            detail="User already exists"
        )

    fake_db[user.username] = {

        "email": user.email,

        "password":
        hash_password(
            user.password
        )
    }

    return {
        "message":
        "Registration Successful"
    }


# ---------------------
# Login
# ---------------------

@router.post("/login")
def login(
    user: UserLogin
):

    db_user = fake_db.get(
        user.username
    )

    if not db_user:

        raise HTTPException(
            status_code=401,
            detail="User not found"
        )

    if not verify_password(
        user.password,
        db_user["password"]
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid Password"
        )

    token = create_access_token(
        {
            "sub":
            user.username
        }
    )

    return {

        "access_token":
        token,

        "token_type":
        "bearer"
    }