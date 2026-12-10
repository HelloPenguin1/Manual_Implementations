# Technical Incident & Research Triage Agent

## Problem Statement

### Context

Build a **Technical Incident & Repository Triage Agent** from scratch in
Python.

When an engineering incident, regression report, or dependency issue
arrives, the agent must investigate **local/workspace code or
documentation** and **external/live technical context** iteratively
rather than guessing from parametric memory.

To avoid toy problems (such as calculators or hardcoded lookups), the
agent will connect via the **Model Context Protocol (MCP)** to two
genuinely useful MCP tools:

1.  **`search_codebase` (or `read_repo_file`)**
    -   An MCP tool backed by a local project repository or
        documentation directory.
    -   Searches symbols, configuration files, error strings, or recent
        commits/diffs.
    -   Returns bounded, cited snippets with file paths and line ranges
        rather than dumping entire files.
2.  **`query_docs_or_issues`**
    -   An MCP tool backed by a live API, search endpoint, or
        documentation/issue source.
    -   Retrieves up-to-date specifications or known failure modes, such
        as official library documentation, release notes, or public
        issue/CVE data.

------------------------------------------------------------------------

## Core Requirements

### 1. Custom ReAct Loop (No Agent Framework Abstractions)

-   Implement the **Thought → Action → Observation** state machine (or a
    native tool-call / structured-output equivalent) yourself in Python.
-   Maintain explicit conversation or episode state:
    -   `messages`
    -   `step_count`
    -   `observations`
-   Enforce a maximum iteration cap (`max_steps`).
-   Provide graceful fallback synthesis if the iteration cap is reached.

### 2. Dynamic MCP Tool Discovery & Schema Bridging

-   Connect to your MCP server(s) at runtime using an MCP client.
-   Dynamically list the available tools.
-   Translate MCP tool definitions (`name`, `description`,
    `inputSchema`) into the tool/function format expected by your chosen
    LLM API.
-   Route model tool requests through the MCP client.
-   Feed structured observations back into the loop.
-   Handle both normal outputs and MCP tool execution errors cleanly so
    the model can self-correct.

### 3. Multi-Step Grounded Reasoning & Verification

-   Handle prompts requiring **multi-hop tool use**. For example:
    1.  Find a failing configuration key or error signature in the local
        repository using Tool 1.
    2.  Check version compatibility, breaking changes, or API behavior
        using Tool 2.
    3.  Cross-check the external findings against the local code.
-   Reject unsupported claims: **every factual claim about code or
    external behavior in the final answer must trace back to an
    `Observation` from a tool call.**

### 4. Observability & Failure Modes

Log every step with the following information:

-   `step_index`
-   `thought` / reasoning
-   `tool_name`
-   `arguments`
-   `observation_summary`
-   latency
-   token and error status

Use these logs to inspect execution trajectories and debug infinite
loops or invalid tool arguments.

Handle edge cases, including:

-   Invalid tool arguments.
-   Empty or ambiguous search results.
-   Unreachable external endpoints.
-   Prompt-injection-like text inside retrieved files or
    web/documentation snippets.
