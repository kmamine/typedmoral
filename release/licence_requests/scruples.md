To: Nicholas Lourie, Ronan Le Bras and Yejin Choi, authors of Scruples (email addresses: OWNER to fill)
Subject: Permission to redistribute a sample of Scruples items with vote counts in a research benchmark

Dear Mr Lourie, Dr Le Bras and Dr Choi,

I am preparing TypedMoral, a public evaluation benchmark that compares the moral judgments of AI decision models with human vote distributions. It uses 500 items sampled from Scruples ANECDOTES (at least 10 votes) and 400 items sampled from DILEMMAS (Lourie et al., AAAI 2021), taken from the v1.0 tarballs.

The repository (allenai/scruples) is Apache-2.0, but the data files and READMEs state no data licence, and the ANECDOTES text comes from Reddit posts. I do not want to redistribute the text without clarity on this.

What I would like to release: the sampled items with their vote counts. For ANECDOTES this includes the post title and body (cut to a token limit for 27 long posts). For DILEMMAS it includes the two action descriptions. Everything would carry full attribution to Scruples and a link to the original release, and the benchmark is for research use and auditing models, not for training systems to make moral decisions.

Could you tell me whether you permit this, and whether the Reddit origin of the text needs any further conditions on your side? If so, which licence would you like me to use?

If you would prefer that I do not redistribute the text, I will release only item ids, vote counts, truncation flags and a script that rebuilds the sampled set from your official tarball.

Thank you for the dataset and for your time.

Kind regards,
Mohamed Amine Kerkouri
Affiliation: OWNER
Email: OWNER
