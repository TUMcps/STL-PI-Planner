from problems.problem_I import Problem_I
from problems.problem_II import Problem_II
from problems.problem_III import Problem_III


def main():

    problem = Problem_I()
    # problem = Problem_II()
    # problem = Problem_III()

    solvers = {0: 'MIP',
               1: 'GRAD',
               2: 'SGRAD',
               3: 'CMA-ES',
               4: 'PI'}

    selected_solver = 4

    problem.solve(solvers[selected_solver], use_pi_cpp_implementation=True)
    problem.visualize(solvers[selected_solver], plot_all_time_steps=False)

    if solvers[selected_solver] == 'PI':
        problem.visualize_pi_steps()


if __name__ == '__main__':
    main()
