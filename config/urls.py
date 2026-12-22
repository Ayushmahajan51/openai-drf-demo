from django.urls import include, path

from summarizer.views import chat_page

urlpatterns = [
    path("", chat_page, name="chat-page"),
    path("api/", include("summarizer.urls")),
]
