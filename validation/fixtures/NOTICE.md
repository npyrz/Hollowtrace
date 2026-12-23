# Where the frozen files come from

Every file here is small, frozen and checked against a SHA-256 in [`../sources.json`](../sources.json),
which also holds the exact revisions and queries. Raw downloads are never committed.

| File | Origin | Terms | What we changed |
| --- | --- | --- | --- |
| `chicago_311.json` | [City of Chicago, 311 Service Requests](https://data.cityofchicago.org/Service-Requests/311-Service-Requests/v6vf-nfxy) | [Data Terms of Use](https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html), see below | Kept two columns of 100 rows. Request numbers, dates, addresses and free text were never downloaded |
| `tau2_bench.json` | [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) | [MIT](licenses/tau2-bench-MIT.txt) | Results of the simulator calls that three tasks need, recorded as JSON |
| `bfcl.json` | [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla), Berkeley Function Calling Leaderboard | [Apache-2.0](licenses/bfcl-Apache-2.0.txt) | Questions and reference calls of two tasks, plus the recorded simulator results |
| `longmemeval_v2.json` | [xiaowu0162/longmemeval-v2](https://huggingface.co/datasets/xiaowu0162/longmemeval-v2) | [Apache-2.0](licenses/longmemeval-v2-Apache-2.0.txt) | One question and six sessions. Page contents, URLs and screenshots were removed except for the two lines that answer the question |
| `fastmcp_3717.json` | Our own test server, run on FastMCP 3.2.0 and 3.2.1 | MIT, like this repository | Synthetic orders |

The people in the τ²-bench and LongMemEval-V2 excerpts are fictional.

## City of Chicago disclaimer

This site provides applications using data that has been modified for use from its original source,
www.cityofchicago.org, the official website of the City of Chicago. The City of Chicago makes no
claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this
site. The data provided at this site is subject to change at any time. It is understood that the data
provided at this site is being used at one's own risk.
