4. Outcome when a rule fires versus when it doesn't

For each rule, we compare a business outcome, like average claim cost, between the records the rule fired on and the records it didn't. If a rule that used to pick out expensive claims ends up with about the same average cost as everything else, it has stopped being useful, even if it still fires at the same rate. We track that gap for each rule week by week.

Outcomes take time to develop, so this uses records old enough for the outcome to be known, which means alerts on it come late. Rules that fire on very few records use a rolling 4 weeks, since an average from a handful of records is noise.

The threshold is the normal-week range on each rule's gap, with red after 2 weeks in a row outside the line and yellow after 3. A gap moving toward zero or flipping direction is what we're watching for.
