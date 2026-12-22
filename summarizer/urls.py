from django.urls import path

from .views import AssistantAgentView, ChatView, SummarizeView, WebsiteAgentView

urlpatterns = [
    path("summarize", SummarizeView.as_view(), name="summarize"),
    path("chat", ChatView.as_view(), name="chat"),
    path("agent", AssistantAgentView.as_view(), name="agent"),
    path("website", WebsiteAgentView.as_view(), name="website"),
]
