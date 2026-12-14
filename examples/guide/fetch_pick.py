from contextlib import closing


def main() -> None:
    from robotics_sim.fetch import FetchPickAndPlace, scripted_action

    with closing(FetchPickAndPlace()) as task:
        obs = task.reset(seed=41)
        while True:
            obs = task.step(scripted_action(obs))
            result = task.reference()
            if result.terminated or result.truncated:
                print(result)
                break


if __name__ == "__main__":
    main()
