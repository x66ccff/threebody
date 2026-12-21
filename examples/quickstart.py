"""Direct classification and a separate planar search."""

from threebody import classify, propose_directions, example, classify_many

state = dict(
    masses=[1, 1, 1],
    positions=[[0, -1], [0, 1], [10, 0]],
    velocities=[["-1/2", 0], ["1/2", 0], ["0.792", 0]],
)
print(classify(**state, refine=True))
for r in classify_many(example(k) for k in (0, 48, -48, 192)):
    print(r.label, r.single)
planar = dict(
    masses=[1, 2, 3],
    positions=[[1, 0], [0, 1], [-1, -1]],
    velocities=[[0, 1], [1, 0], [0, -1]],
)
for trial in propose_directions(**planar):
    print(trial.to_dict())
