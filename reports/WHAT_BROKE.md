# What broke, and how we fixed it
One row per problem. Add rows at the bottom. Always paste the exact error text, the cause, and the fix.

| date | who | what I did | error text | cause | fix |
|---|---|---|---|---|---|
| 3 Dec | Kanishk | reviewed (`doorbell_gesture.ipynb`)  after running it | No error shown. The saved source of the TODO 2a/2b, TODO 3 and TODO 4 cells contained `raise NotImplementedError("TODO 2a: calibrate")` and similar, yet those cells had outputs | Unknown. It did not contain the finished code. | Stopped using that copy and worked from Arya's repo notebook, which has TODO 1 to 3 filled in and passing the checks |
