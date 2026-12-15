# DEC-26 — the S3 transport may take an HTTP and crypto dependency

Status: taken · Owner: freya · Last revised: 2026-12-15
Decided: 2026-12-15 · Gates: `DATA-6` · Supersedes: — · Superseded-by: —

## Context

`DATA-6` is the remainder of `DATA-1`. `S3Store` and its mock landed and the mock-conformance
criterion is met; what is missing is the two seams it was built around — a `Transport` and a
`Signer`. The row records two obstacles: no HTTP client, and SigV4 needing SHA-256 and HMAC-SHA256
that "this crate has no dependency for". Nothing in this repository has contacted an S3 service.

[DEC-23](dec-23-dependency-policy.md) removes the first obstacle as a matter of policy. This record
exists because the second obstacle is not a dependency question at all, and saying so is the useful
part: the endpoint and credentials do not exist, and no decision creates them.

## Options measured

| Option | Outcome |
| --- | --- |
| **Approve the dependency in principle**, leave the work bucket-gated | Taken. The port starts the day a bucket exists rather than re-opening the argument then |
| Defer until the bucket exists | Rejected, though it has a real argument: the endpoint, addressing style and credentials could change what is needed. It costs a round trip for a ruling already implied by DEC-23 |
| Vendor SigV4 and hand-roll SHA-256/HMAC | Rejected. It avoids a dependency for no benefit and puts cryptographic primitives in a motion-capture repository, which is the one place an open policy should still say no |

## Decision

An HTTP client and a SHA-256/HMAC-SHA256 implementation are approved for `mocap-data` when
`DATA-6` is written. The primitives come from a crate; they are not hand-rolled.

`DATA-6`'s dependency column is re-filed from `decision + bucket` to **the bucket alone**. The
decision half is spent.

## Consequences

- Nothing is written until there is a service to write against. This record changes a blocker's
  description, not the state of any code.
- The licence of whichever HTTP and crypto crates are chosen joins the open licence audit rather
  than being settled here.
- `S3Store`'s mock and its conformance suite are the specification the real transport must match:
  the criterion is the same transcript against a throwaway prefix, which is already written down.

## Residual

Credentials are not addressed. A real bucket means secrets reaching a process in this workspace,
and nothing here says where they come from or how they are kept out of logs — `mocap-data` has no
story for that, and the first real `get` is when it would be needed.
