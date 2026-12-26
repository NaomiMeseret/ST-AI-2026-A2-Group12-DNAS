# Canonical hashing of NAS-Bench-201 cells (task A1)

Code: `src/hashing/canonical.py`. Tests: `tests/test_hashing.py`, with an independent
brute-force classifier in `tests/hashing_bruteforce.py`.

## The cell
4 nodes (0 input, 1 and 2 intermediate, 3 output), 6 edges in the fixed order
0->1, 0->2, 1->2, 0->3, 1->3, 2->3. An encoding x in {0..4}^6 gives each edge one
label: 0 none, 1 skip_connect, 2 conv1x1, 3 conv3x3, 4 avg_pool3x3.
Operations label edges, not nodes.

## Rules
1. **Labels.** The five labels stay distinct. An edge labelled none is removed.
   skip_connect is an ordinary label and is not contracted away (conservative).
2. **Pruning.** In the graph left after rule 1, an intermediate node is dead if it has
   no path from node 0 or no path to node 3. A dead node and its edges are removed,
   repeated until nothing changes (one pass is enough on a DAG; the loop is a safeguard).
   The label of any removed edge has no effect on the class.
3. **Input and output.** Nodes 0 and 3 keep their identity and are never pruned,
   relabelled or swapped.
4. **Intermediate nodes.** Surviving intermediate nodes may be relabelled by any permutation
   that keeps every edge pointing forward. If edge 1->2 survives, the order is fixed.
   Otherwise the survivors are interchangeable, and a single survivor becomes node 1.
   The canonical form is the lexicographically smallest sorted list of (u, v, label).
5. **No input-to-output path.** Node 3 unreachable from node 0: one class, constant hash,
   constant representative.
6. **Same class means same graph, not the same record.** The benchmark stores one record
   per encoding. Whether records inside a class are equal is measured in C2.

## API
| Function | Returns |
|---|---|
| `canonical_form(x)` | sorted tuple of `(u, v, label)`, or `("no-path",)` |
| `canonical_hash(x)` | 16 hex digits (SHA-256 of the form); deterministic, no random numbers |
| `canonical_representative(x)` | the lexicographically smallest encoding of x's class (= smallest base-5 index), independent of search order |
| `class_count()` | number of classes over all 15,625 encodings |

Invalid input (wrong length, a code outside 0..4, non-integers) raises `ValueError`.

## Examples
* conv3x3 on 0->1 and conv1x1 on 1->3, rest none, is the same class as conv3x3 on 0->2 and
  conv1x1 on 2->3, rest none (swap, because 1->2 is absent). The representative is
  `(0, 3, 0, 0, 0, 2)`.
* conv3x3 on 0->1 with 1->2 and 1->3 both none: node 1 cannot reach node 3, so it is dead and
  edge 0->1 is removed. The class is the same as the all-none cell (no input-to-output path).
* A skip_connect on 0->1->3 is not the same class as a direct edge 0->3.

## Verified numbers (printed by the tests)
* 8,765 classes over the 15,625 encodings, from the fast code and from the brute force,
  with the same partition (not only the same count).
* Class sizes: 8,080 classes of size 1; 600 of size 2; 80 of size 58; 5 of size 341.
* The no-path class has exactly 341 members. These are the 341 encodings that fail the
  feasibility rule of Section 3.3.1, so the feasibility rule and rule 5 agree.
* This count follows OUR rules (skip_connect kept distinct). Do not compare it with a count
  from another paper unless that paper uses the same rules.

## Independent check
`tests/hashing_bruteforce.py` finds the edges that lie on some 0->3 path by enumerating every
simple path, and relabels by trying every permutation of nodes 1 and 2 (keeping those that
leave all edges pointing forward). It shares no code with the fast version. Property tests:
idempotence, hash(representative(x)) = hash(x), invariance under permitted relabelling,
invariance to labels on removed edges, the no-path class, the case where 1->2 survives,
a single surviving node, and the all-none cell.

## Controlled HashOn/HashOff comparison

`experiments/hash_comparison/` provides a matched CIFAR-10 comparison. Both
arms use the same persisted 40 initial encodings per seed and standard
random-reset mutation. HashOff retains exact-encoding cache keys; HashOn uses
canonical-class keys and the `min_encoding` representative. This choice is
necessary because equivalent encodings can have different stored benchmark
objective records. The experiment logs exact encoding duplicates,
canonical-equivalence detections, cache hits, distinct graph evaluations,
unique budget entries, and benchmark calls separately. See
`experiments/hash_comparison/README.md` for the commands and output contract.
