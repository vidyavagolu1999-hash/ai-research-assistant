from fastapi import APIRouter

from app.api.v1 import documents, search, qa, compare, summarize, classify, chat, analytics

api_router = APIRouter()
api_router.include_router(documents.router)
api_router.include_router(search.router)
api_router.include_router(qa.router)
api_router.include_router(compare.router)
api_router.include_router(summarize.router)
api_router.include_router(classify.router)
api_router.include_router(chat.router)
api_router.include_router(analytics.router)
