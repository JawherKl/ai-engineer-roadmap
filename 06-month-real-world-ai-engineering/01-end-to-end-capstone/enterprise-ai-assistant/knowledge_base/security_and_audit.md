# Security, Access and Audit Logs

## Single sign-on

Workspace owners on the Business plan can configure SAML single sign-on in Settings → Security → Identity. The owner must verify the identity-provider metadata before enabling enforcement. Administrators should test a non-owner account before requiring SSO for every member.

## Audit log retention

Audit events are retained for 180 days in the standard workspace. Enterprise workspaces can request a 365-day retention extension through their account representative. Exported audit files should be stored according to the customer's own retention and access policy.

## Credentials and access

API keys are shown only when created. Store them in a secrets manager, rotate them after suspected exposure, and never paste them into support tickets. Workspace administrators can revoke a key from Settings → Developer → API Keys.
