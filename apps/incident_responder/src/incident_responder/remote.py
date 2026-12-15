"""The deployed responder's HTTP API as an InspectionClient signed with the operator's AWS keys.

The API sits behind an IAM-authenticated Lambda Function URL, so every request is signed
with SigV4 for the lambda service in the Function URL's own region. The keys come from the
default boto3 session (the environment, a profile, SSO) and stay inside botocore's
credentials object, which re-reads refreshable keys on every request; nothing here copies
them anywhere else.
"""

from re import compile
from urllib.parse import urlsplit

from boto3 import Session
from botocore.exceptions import BotoCoreError
from httpx import BaseTransport
from primitives_aws.a2a import sigv4_signer

from incident_responder.inspection import HttpInspection

DEFAULT_REGION = "us-east-1"
SERVICE = "lambda"
FUNCTION_URL_HOST = compile(r"^[a-z0-9]+\.lambda-url\.([a-z0-9-]+)\.on\.aws$")


def signing_region(url: str, *, region: str | None, session_region: str | None) -> str:
    """The region to sign requests to url in.

    An explicit region (AWS_REGION) wins; otherwise a Function URL
    (`<id>.lambda-url.<region>.on.aws`) names its own region; otherwise the session's
    region, else us-east-1. A signature for another region than the URL's is refused by
    the Function URL with 403.
    """
    if region:
        return region
    found = FUNCTION_URL_HOST.match(urlsplit(url).hostname or "")
    if found is not None:
        return found.group(1)
    return session_region or DEFAULT_REGION


def remote_client(
    url: str, *, region: str | None = None, transport: BaseTransport | None = None
) -> HttpInspection:
    """An HttpInspection of the API at url, signing as the default boto3 session's identity.

    The signing region is chosen by signing_region; transport replaces the network, as in
    tests. Raises ValueError when the session finds no credentials or cannot be read, such
    as a missing profile; the error names its type alone.
    """
    try:
        session = Session()
        credentials = session.get_credentials()
    except BotoCoreError as error:
        raise ValueError(f"AWS credentials could not be read: {type(error).__name__}") from error
    if credentials is None:
        raise ValueError("no AWS credentials found: sign in (aws sso login) or set a profile")
    chosen = signing_region(url, region=region, session_region=session.region_name)
    signer = sigv4_signer(credentials, chosen, SERVICE)
    return HttpInspection(url, signer=signer, transport=transport)
