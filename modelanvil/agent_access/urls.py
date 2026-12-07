"""Routes for agent access.

``site_urlpatterns`` live at the site root because OAuth discovery and the MCP
endpoint have fixed, well-known locations. ``api_urlpatterns`` are mounted under
``/api/v1/agent-access/`` for the web app.
"""
from django.urls import path

from modelanvil.agent_access import mcp, views

site_urlpatterns = [
    path(".well-known/oauth-protected-resource", views.protected_resource, name="oauth-protected-resource"),
    path(".well-known/oauth-protected-resource/mcp", views.protected_resource, name="oauth-protected-resource-mcp"),
    path(".well-known/oauth-authorization-server", views.authorization_server, name="oauth-authorization-server"),
    path("oauth/authorize", views.authorize, name="oauth-authorize"),
    path("oauth/token", views.token, name="oauth-token"),
    path("oauth/register", views.register, name="oauth-register"),
    path("oauth/revoke", views.revoke, name="oauth-revoke"),
    path("oauth/mcp-callback", views.mcp_callback, name="oauth-mcp-callback"),
    path("oauth/mcp-client.json", views.mcp_client_document, name="oauth-mcp-client"),
    path("mcp", mcp.endpoint, name="mcp"),
    path("mcp/", mcp.endpoint),
]

api_urlpatterns = [
    path("", views.AgentAccessInfo.as_view(), name="agent-access"),
    path("requests/<str:handle>/", views.AuthorizationRequestView.as_view(), name="agent-access-request"),
    path("requests/<str:handle>/<str:decision>/", views.AuthorizationDecisionView.as_view(), name="agent-access-decision"),
    path("grants/", views.GrantList.as_view(), name="agent-access-grants"),
    path("grants/<uuid:grant_id>/", views.GrantDetail.as_view(), name="agent-access-grant"),
    path("grants/<uuid:grant_id>/activity/", views.GrantActivity.as_view(), name="agent-access-grant-activity"),
    path("servers/", views.RemoteServerList.as_view(), name="agent-access-servers"),
    path("servers/<uuid:server_id>/", views.RemoteServerDetail.as_view(), name="agent-access-server"),
    path("servers/<uuid:server_id>/<str:action>/", views.RemoteServerAction.as_view(), name="agent-access-server-action"),
]
