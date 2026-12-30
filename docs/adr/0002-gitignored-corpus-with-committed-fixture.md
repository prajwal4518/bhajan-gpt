# Gitignored Bhajan Corpus with a tiny committed Test Fixture

We keep all **Raw Snapshots** and the normalized **Bhajan Corpus** under gitignored `data/`, fetched locally by a polite, rate-limited script that takes its source URL from local configuration and respects `robots.txt`, and commit only a 3-**Bhajan** **Test Fixture** for offline automated tests. This avoids committing bulk third-party content or hardcoding third-party source domains in public git history while keeping every test fast, deterministic, and runnable without network access.

## Considered Options

- **Commit the scraped corpus to git**: Gives instant reproducibility on clone, but bloats repository history and republishes ~2,100 third-party pages in a public repo (hard to undo once pushed).
- **Fetch live pages during tests**: Avoids storing any fixture, but makes tests flaky, slow, and dependent on external uptime.

## Consequences

- Anyone cloning the repository must run the fetcher locally (or mount cached `data/` on Colab) before full training or **Grounded Q&A** indexing.
- The **Test Fixture** must exercise both Marathi and Hindi Devanagari characters, **Chorus**, and multiple **Stanzas** so offline tests still cover real corpus edge cases.
