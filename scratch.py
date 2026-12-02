3. Weekly record count

Each week, we count how many records went through the rules in total. The percent-based checks can hide a change in volume, and a sudden jump or drop in the total often explains why other numbers moved. A big drop can mean part of a data load never arrived. A jump can mean a new operating unit came on. A count of zero means nothing came through at all.

For the threshold, use the normal-week range on the weekly count. Record volume is often seasonal, so check the first year of history for a repeating pattern and adjust the limits if there is one. A count of zero is an alert right away, with no waiting. For everything else, the usual rule applies: red after 2 weeks in a row outside the line, yellow after 3. The list of onboarding dates will explain most of the jumps.

4. Outcome when a rule fires versus when it doesn't

For each rule, we compare a business outcome, like average claim cost, between the records the rule fired on and the records it didn't. The gap between those two numbers shows whether the rule is still telling us something. If a rule that used to pick out expensive claims now has about the same average cost as everything else, the rule has stopped being useful, even if it still fires at the same rate. We track that gap week by week for each rule.

Outcomes take time to show up, so each week's calculation uses records old enough that the outcome has developed. That means this check runs behind the others, and an alert on it will come late. We also skip any rule that fired on too few records in the period, because an average from a handful of records is just noise. For rules that fire rarely, use a rolling 4 weeks to get enough records.

For the threshold, use the normal-week range on the gap for each rule, built from the weekly history. A gap that moves toward zero, or flips direction, is what we're looking for. Red after 2 weeks in a row outside the line, yellow after 3. The size of the gap in the early weeks is also worth a look, since a rule with a small gap from the start was never very informative.
