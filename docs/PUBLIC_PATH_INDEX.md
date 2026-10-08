# Portable source and resource index

[`PUBLIC_PATH_INDEX.tsv`](PUBLIC_PATH_INDEX.tsv) is a derived index for 198
device-local path fields found in 17 files of the current release candidate.
It does not reproduce those local paths. Each row identifies the audited file
and field, its role, an exact repository-relative file or a resource ID, and
the present access status. Repeated fields remain separate rows so they can
be reconciled against the original byte-level records.

The publication index retains historical identities: `audited_file_sha256`
identifies the file in the field-level audit, and `candidate_file_sha256`
identifies the local candidate when this index was first built.
`published_file` and `published_file_sha256` identify the file actually included
in this portable publication candidate. For four frozen figure records, this
is a `.public` sidecar; the original remains in the private manuscript archive.
`linked_sha256` and `linked_bytes`, when present, identify the referenced artifact. A
`repository_path` is assigned only when the current candidate contains a file
with the registered SHA-256. A `resource_id` is an identity, not a download URL
or a claim that redistribution is permitted.

| Access status | Fields | Meaning |
| --- | ---: | --- |
| `CANDIDATE_FILE_HASH_VERIFIED` | 20 | A candidate repository file exactly matches the registered artifact hash. Final Git inclusion still needs checking. |
| `ARCHIVE_ONLY_NO_PUBLIC_ACCESS` | 127 | The input or native result is identified by a submission-archive-relative ID, size and hash; no public access route is registered. |
| `PUBLIC_EVIDENCE_POINTER_UNRESOLVED` | 23 | A capability-table claim points to an internal source whose public equivalent has not been verified. |
| `HISTORICAL_DEVICE_COMMAND_ONLY` | 21 | The registered Device A or Device B command remains a historical example. It requires verified local inputs and paths. |
| `PRIVATE_EVIDENCE_NOT_DISTRIBUTED` | 4 | Registered figure evidence has no exact included candidate file. |
| `REGISTERED_SOURCE_VERSION_UNRESOLVED` | 1 | The registered Stage1 figure selection script hash does not match an included source. |
| `LEGACY_SOURCE_IDENTITY_ONLY` | 1 | The CYCLOPS legacy source is identified by its recorded hash; its original file is not distributed here. |
| `THIRD_PARTY_ACCESS_AND_RIGHTS_UNRESOLVED` | 1 | The LINGER resource has a recorded provider file ID and hash, but public access and redistribution are not established. |

The original path-bearing manifests, source tables and historical result
identities remain unchanged in the private manuscript archive. The
`benchmark/stage1/data/files.tsv` and `benchmark/stage2/data/files.tsv`
catalogs are historical archive registrations, not lists of files
distributed in this Git candidate. The three Stage2 frozen-source rows
retain the original paths and SHA-256 values; some Stage1 rows record
earlier versions of files also present in this candidate.
This index does not make an unavailable input
available or close the scientific reproduction and licensing gates. Figure
source values and method capability claims must be checked against their
registered evidence before any public release.

The internal derivation record stores a field-by-field reconciliation and
the transformation script hash. Its audited field table SHA-256 is
`dd3738b367210faaf094ed3a5a9bd2e3a91d7b0108e99507e30e99ba982df0ee`;
the transformation script SHA-256 is
`652ba948ebd5df01acb36069f50a69e2afa934f2a90915680b85c29c6f2704bd`.
