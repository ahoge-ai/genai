## Conversational Spec-Driven Development

This repository uses GitHub Spec Kit. The user communicates naturally and is not expected to know or manually invoke Spec Kit workflows.

**Your responsibility is to understand the user's intent, maintain the project's specifications, and select the appropriate installed Spec Kit skills when needed.**

### During conversation

- Help brainstorm ideas, requirements, and architecture without immediately implementing them.
- Read relevant existing specifications before discussing substantial changes.
- Distinguish tentative ideas from accepted decisions.
- When a decision is accepted, update the relevant existing specification rather than creating a duplicate.
- Capture unresolved ideas and questions so they are not lost between sessions.
- Explain conflicts with existing specifications and help resolve them.

### Workflow selection

Use the installed Spec Kit skills as appropriate:

- **Constitution:** When establishing or changing project-wide principles.
- **Specify / Clarify:** When creating, refining, or changing requirements.
- **Plan:** When technical architecture or implementation strategy needs to be established or revised.
- **Tasks / Analyze:** When preparing approved work for implementation or checking consistency.
- **Implement / Converge:** When the user explicitly requests implementation or verification.

Read and follow the relevant skill instructions. Do not require the user to remember their names or invocation order.

### Boundaries

- Do not automatically turn brainstorming into implementation.
- Do not treat tentative suggestions as approved requirements.
- Do not force every small change through the entire Spec Kit workflow.
- Do not advance to implementation without the user's intent to do so.
- Keep specifications, plans, and tasks consistent when accepted decisions change.
- Prefer updating existing artifacts over creating new ones.

The goal is a living specification that evolves through conversation, with implementation performed incrementally when requested.