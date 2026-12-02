1. Per-rule firing rates. Track how often each rule fires per period and compare to its own history (a control chart or a z-score against a trailing window works fine). A rule that suddenly drops to zero or spikes is almost always an upstream change: a field renamed, a text format shifted, a new code, a null that used to be populated. This single check catches most real-world breakage.

2. Input health for the fields the rules read. Null rates, value distributions, new or unseen categories, and for text-matching rules, changes in vocabulary or formatting. Rules are brittle to exactly this kind of drift, so monitor the inputs separately from the outputs.

3. Coverage and overlap. What share of records matches no rule, exactly one, or several? Track co-firing between rules and cases where rules give conflicting outputs. This also surfaces dead rules (never fire), redundant rules (always fire alongside another), and gaps where records fall through to a default.

4. Outcome quality per rule. Precision, false positive rate, and lift against whatever ground truth you have, even if it arrives late. When labels are thin or delayed, use a stratified human-review sample of both fired and not-fired records, which also gives you an estimate of what the rules miss. Rules that were accurate at launch often decay as the business or the data changes.

5. Decision-level metrics. Distribution of the final outputs (routes, flags, scores), plus override rate, manual rework rate, and downstream escalations. If people keep overriding a rule's decisions, that's a monitoring signal even without labels.

6. Change governance. Version the rule set, keep a change log, and annotate dashboards with the dates rules changed, so you can tell a rule edit from real drift. Before shipping changes, backtest on historical data or run the new version in shadow mode next to the live one. For bigger changes, a champion/challenger or holdout setup lets you compare outcomes.

7. Periodic rule review. On a set cadence (quarterly is common), review each rule's firing rate and precision, and retire or rewrite the ones that no longer earn their place. Without this, rule sets only grow.
