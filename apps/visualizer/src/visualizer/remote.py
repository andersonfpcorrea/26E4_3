"""The deployed responder's signed client, shared with the other front ends.

The client itself lives in incident_responder.remote so every front end that reads the
deployed API signs the same way; the visualizer reaches it through this module.
"""

from incident_responder.remote import remote_client, signing_region

__all__ = ["remote_client", "signing_region"]
