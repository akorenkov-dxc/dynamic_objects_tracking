---
name: do_review
description: 'Perform systematic code review of entire codebase as a senior SW engineer. Use for: comprehensive code quality audits, tracking review findings over time, comparing changes across revisions. Reviews 7 aspects: Simplification, Dead code, Duplication (within & existing), Performance, Interface audit, Error handling, Testing patterns.'
argument-hint: 'Optional: specific focus area (e.g., "performance", "dead code") or leave blank for full review'
---

# Code Review Skill (do_review)

Act as a senior software engineer performing a comprehensive code review.

## When to Use

- Systematic audit of the entire codebase
- Track code quality improvements over time
- Compare current state against previous reviews
- Identify patterns and regressions

## Procedure

### 1. Find Previous Review

Search for the most recent `docs/CODE_REVIEW_*.md` file (latest by date).
- If found: note the findings, status markers (✅ FIXED, ⚠️ OPEN, 🆕 NEW), and dates
- If not found: this is the first review; proceed with fresh baseline

### 2. Perform Fresh Code Review

Examine the **entire codebase** systematically across 7 aspects:

#### **Simplification**
- Can any function be shorter without losing clarity?
- Are there nested conditions that could be flattened?
- Unnecessary variables or intermediate steps?
- Lines that could be combined?

#### **Dead Code**
- Unused functions, classes, or variables?
- Commented-out code blocks?
- Unreachable branches?
- Unused imports or dependencies?

#### **Duplication Within Changes**
- Similar logic repeated in same file?
- Common patterns that should be extracted to helper?
- Repeated error handling or validation?

#### **Duplication with Existing Code**
- Does this logic already exist elsewhere in codebase?
- Could existing utilities/helpers be reused?
- Are there conflicting implementations?

#### **Performance (CPU & Memory)**
- Unnecessary list copies or deep recursion?
- O(n²) algorithms that could be O(n)?
- Large allocations in loops?
- File I/O or network calls that could be batched?
- Database queries that could be optimized?

#### **Interface Audit**
- Function signatures clear and minimal?
- Return types consistent?
- Public API surface well-defined?
- Coupling between modules appropriate?
- Could be made more reusable?

#### **Error Handling & Edge Cases**
- Missing null checks or type validation?
- Exception handling too broad or too narrow?
- Recovery strategies appropriate?
- Boundary conditions tested?

### 3. Compare With Previous Review

For each finding in the new review:
- **Already reported as ⚠️ OPEN**: Keep as ⚠️ OPEN (no change)
- **Fixed in codebase since last review**: Mark as **✅ FIXED** and note what changed
- **Never before reported**: Mark as **🆕 NEW**

### 4. Write Review Report

Create `docs/CODE_REVIEW_{YYYY-MM-DD}.md` (today's date) with:

```markdown
# Code Review — {DATE}

## Summary
- ✅ **Fixed**: N items
- ⚠️ **Open**: N items
- 🆕 **New**: N items

## Findings

### Simplification
- 🆕 NEW: [Finding 1]
- ✅ FIXED: [Finding 2] → changed: what was done
- ⚠️ OPEN: [Finding 3]

### Dead Code
...

### Duplication (Within)
...

### Duplication (Existing)
...

### Performance
...

### Interface Audit
...

### Error Handling
...

## Notes
- [Any context or patterns observed]
- [Trends in code quality]
```

### 5. Report Summary

Show the user:
- Total **fixed** items (✅)
- Total **open** items (⚠️)
- Total **new** items (🆕)
- File location: `docs/CODE_REVIEW_{YYYY-MM-DD}.md`

## Notes

- **Baseline vs Refinement**: First review establishes baseline. Subsequent reviews track improvement.
- **Keep context**: Reference file names and line numbers for actionable findings.
- **Resolve vs Decide**: OPEN items may be accepted technical debt. Mark accordingly.
- **Focus**: If argument specifies an aspect (e.g., "performance"), emphasize that area but still audit all 7.
