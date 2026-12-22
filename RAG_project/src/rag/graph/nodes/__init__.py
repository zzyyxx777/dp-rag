"""图节点。一个节点只做一件能单独测的事。"""

from rag.graph.nodes.route import ROUTES, RouteDecision, route_query

__all__ = ["ROUTES", "RouteDecision", "route_query"]
