import csv
import os
import random
import networkx as nx
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

BUDGET = 1500
ROUNDS = 8

FRIENDSHIPS_FILENAME = 'HeadBook_friendships.csv'
PROBABILITIES_FILENAME = 'probabilities.csv'
COSTS_FILENAME = 'costs.csv'
EXAMPLE_INFLUENCERS_FILENAME = '123456789_987654321.csv'


def read_graph(filename=FRIENDSHIPS_FILENAME):
	'''Reads the friendship graph from a CSV file.

	Args:
		filename (str): The path to the CSV file containing friendships.
						Expected format: 'user,friend' per line.

	Returns:
		nx.Graph: A NetworkX graph object representing the social network.
				Returns None if the file cannot be read.
	'''
	try:
		df = pd.read_csv(filename)
		graph = nx.from_pandas_edgelist(df, source='user', target='friend')
		print(f'Successfully read graph from {filename}')
		return graph
	except FileNotFoundError:
		print(f'Error: File not found - {filename}')
		return None
	except Exception as e:
		print(f'Error reading graph from {filename}: {e}')
		return None


def read_probabilities(filename=PROBABILITIES_FILENAME):
    '''Reads each user's personal reaction probabilities from a CSV file.

    Args:
        filename (str): Path to the CSV file.
                        Expected columns: node, p_plus, p_minus, a_plus, a_minus.

    Returns:
        dict: {user_id (int): {'p_plus': float, 'p_minus': float,
                                'a_plus': float, 'a_minus': float}}
              Returns None if the file cannot be read.
    '''
    probabilities = {}
    try:
        df = pd.read_csv(filename)
        for _, row in df.iterrows():
            user_id = int(row['node'])
            probabilities[user_id] = {
                'p_plus':  float(row['p_plus']),
                'p_minus': float(row['p_minus']),
                'a_plus':  float(row['a_plus']),
                'a_minus': float(row['a_minus']),
            }
        print(f'Probabilities loaded for {len(probabilities)} users.')
        return probabilities
    except FileNotFoundError:
        print(f'Error: File not found - {filename}')
        return None
    except Exception as e:
        print(f'Error reading probabilities: {e}')
        return None


def read_costs(filename=COSTS_FILENAME):
	'''Reads influencer costs from a CSV file.

	Args:
		filename (str): The path to the CSV file containing costs.
						Expected format: 'user_id,cost' per line.

	Returns:
		dict: A dictionary mapping user IDs (int) to their costs (float).
			  Returns None if the file cannot be read.
	'''
	costs = {}
	try:
		with open(filename, 'r') as f:
			reader = csv.reader(f)
			header = next(reader) # Skip header row
			for row in reader:
				user_id = int(row[0])
				cost = float(row[1])
				costs[user_id] = cost
		print(f'Successfully read costs from {filename}')
		return costs
	except FileNotFoundError:
		print(f'Error: File not found - {filename}')
		return None
	except Exception as e:
		print(f'Error reading costs from {filename}: {e}')
		return None



def simulate_influence(graph, initial_influencers, probabilities, rounds=ROUNDS):
    '''Runs one simulation of the influence cascade on Headbook.

    Args:
        graph (nx.DiGraph): The Headbook social network.
        initial_influencers (list of int): User IDs to seed as Pro at round 0.
        probabilities (dict): Per-user reaction probabilities (from read_probabilities).
        rounds (int): Number of cascade rounds (default: ROUNDS).

    Returns:
        int: Net support = (number of Pro users) - (number of Anti users) at the end of the simulation.
    '''
    # Initialise all users as Unaffected 
    states = {node: 'U' for node in graph.nodes()}

    for node in initial_influencers:
        if node not in states:
            print(f'Warning: user {node} does not exist in the graph — skipped.')
            continue
        states[node] = 'P'

    # newly_active tracks who just changed state this round (they send messages next round)
    newly_active = {node: 'P' for node in initial_influencers if node in states}

    for _ in range(rounds):
        if not newly_active:
            break  # no new messages to send - cascade has stopped

        # Collect incoming messages for each reachable Unaffected user
        messages_received = {}
        for sender, msg_type in newly_active.items():
            for target in graph.neighbors(sender):
                if states[target] == 'U':
                    if target not in messages_received:
                        messages_received[target] = {'P': 0, 'A': 0}
                    messages_received[target][msg_type] += 1

        # Each Unaffected user evaluates their received messages
        next_active = {}
        for node, msgs in messages_received.items():
            p = probabilities.get(node, {'p_plus': 0, 'p_minus': 0, 'a_plus': 0, 'a_minus': 0})
            X_P = 0
            X_A = 0
            # Pro messages
            for _ in range(msgs['P']):
                if random.random() < p['p_plus']:
                    X_P += 1 # positive reaction
                if random.random() < p['p_minus']:
                    X_A += 1 # boomerang
            # Anti messages
            for _ in range(msgs['A']):
                if random.random() < p['a_plus']:
                    X_A += 1 # negative reaction
                if random.random() < p['a_minus']:
                    X_P += 1 # counter-boomerang

            # Decide new state based on net influence
            if X_P > X_A:
                states[node] = 'P'
                next_active[node] = 'P'
            elif X_A > X_P:
                states[node] = 'A'
                next_active[node] = 'A'
            # In the case of a tie, node stays undecided

        newly_active = next_active

    total_P = sum(1 for s in states.values() if s == 'P')
    total_A = sum(1 for s in states.values() if s == 'A')
    return total_P - total_A


def read_influencers_from_csv(filename, costs):
	'''Reads selected influencers from a student's CSV file and validates them.

	Args:
		filename (str): The path to the student's influencer CSV file.
						Expected format: 'user_id' per line (header 'user_id').
		costs (dict): Dictionary mapping user IDs to costs.

	Returns:
		list: A list of validated influencer user IDs (int).
			  Returns None if validation fails or file cannot be read.
	'''
	selected_influencers = []
	total_cost = 0
	try:
		with open(filename, 'r') as f:
			reader = csv.reader(f)
			header = next(reader)
			if header != ['user_id']:
				print(f'Error: Invalid header in {filename}. Expected ["user_id"], got {header}.')
				return None

			seen_ids = set()
			for i, row in enumerate(reader):
				if len(row) == 1:
					try:
						user_id = int(row[0])
						# Check if user exists in cost data (implies they exist in the graph potentially)
						if user_id not in costs:
							print(f'Error: Influencer {user_id} from {filename} (line {i+2}) not found in cost data.')
							return None
						# Check for duplicates within the file
						if user_id in seen_ids:
							print(f'Error: Duplicate influencer ID {user_id} found in {filename} (line {i+2}).')
							return None

						selected_influencers.append(user_id)
						seen_ids.add(user_id)
						total_cost += costs.get(user_id, 0) # Add cost, default to 0 if somehow missing post-check

					except ValueError:
						print(f'Error: Invalid user ID format in {filename} on line {i+2}: {row[0]}.')
						return None
				else:
					print(f'Error: Invalid row format in {filename} on line {i+2}: {row}. Expected single user ID.')
					return None

		# Check budget constraint
		if total_cost > BUDGET:
			print(f'Error: Total cost of selected influencers ({total_cost:.2f}) exceeds budget ({BUDGET}).')
			return None

		print(f'Successfully read and validated influencers from {filename}.')
		print(f'Total influencers: {len(selected_influencers)}, Total cost: {total_cost:.2f}, Budget: {BUDGET}')
		return selected_influencers

	except FileNotFoundError:
		print(f'Error: File not found - {filename}')
		return None
	except Exception as e:
		print(f'Error reading influencers from {filename}: {e}')
		return None


def submit_influencers(influencer_list, id1, id2, costs, filename=None):
    '''Validates your influencer selection and writes it to a submission CSV.

    Args:
        influencer_list (list of int): Your chosen influencer user IDs.
        id1 (str): First student ID number (as a string).
        id2 (str): Second student ID number (as a string).
        costs (dict): Cost dictionary from read_costs().
        filename (str, optional): Output filename. Defaults to 'id1_id2.csv'.

    Returns:
        bool: True if the file was created successfully, False otherwise.
    '''
    if filename is None:
        filename = f'{id1}_{id2}.csv'

    if not isinstance(influencer_list, list):
        print('Error: influencer_list must be a list.')
        return False
    if not (isinstance(id1, str) and id1 and isinstance(id2, str) and id2):
        print('Error: Student IDs must be non-empty strings.')
        return False
    if not influencer_list:
        print('Warning: The influencer list is empty.')

    validated  = []
    seen       = set()
    total_cost = 0.0

    for i, influencer in enumerate(influencer_list):
        try:
            influencer = int(float(influencer))
        except (ValueError, TypeError):
            print(f'Error: Item {i+1} is not a valid integer: {influencer}')
            return False

        if influencer not in costs:
            print(f'Error: user_id {influencer} does not exist in the network.')
            return False
        if influencer in seen:
            print(f'Error: Duplicate user_id {influencer}.')
            return False

        seen.add(influencer)
        total_cost += costs[influencer]
        validated.append(influencer)

    if total_cost > BUDGET:
        print(f'Error: Total cost {total_cost:.0f} exceeds budget {BUDGET}.')
        return False

    try:
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['user_id'])
            for user_id in sorted(validated):
                writer.writerow([user_id])
        print(f'Submission saved to {filename} '
              f'({len(validated)} influencers, cost {total_cost:.0f} / {BUDGET}).')
        return True
    except Exception as e:
        print(f'Error writing file: {e}')
        return False


if __name__ == '__main__':
    print('--- Campaign Influence Simulation ---')

    # Load data 
    print('\nLoading data files...')
    graph         = read_graph()
    probabilities = read_probabilities()
    costs         = read_costs()

    if graph is None or probabilities is None or costs is None:
        print('\nError loading essential data. Exiting simulation.')
    else:
        print(f'\nReading example influencers from {EXAMPLE_INFLUENCERS_FILENAME}...')
        if not os.path.exists(EXAMPLE_INFLUENCERS_FILENAME):
            print(f'Error: File not found — {EXAMPLE_INFLUENCERS_FILENAME}')
            print('Cannot run simulation without an influencer selection file.')
        else:
            example_influencers = read_influencers_from_csv(EXAMPLE_INFLUENCERS_FILENAME, costs)

            if example_influencers is not None:
                print('\nRunning simulation with example influencers...')
                score = simulate_influence(graph, example_influencers, probabilities)
                print(f'\n--- Simulation Complete ---')
                print(f'Net Support (Pro - Anti) after {ROUNDS} rounds: {score}')

                print('\nAttempting to create a demonstration submission file using example influencers...')
                # Replace with actual student IDs when used
                STUDENT_ID_1 = '123456789' # Example ID (string)
                STUDENT_ID_2 = '987654321' # Example ID (string)
                success = submit_influencers(example_influencers, STUDENT_ID_1, STUDENT_ID_2, costs)
                if success:
                    submission_filename = f'{STUDENT_ID_1}_{STUDENT_ID_2}.csv'
                    print(f'Demonstration submission file "{submission_filename}" created.')
                else:
                    print('Failed to create demonstration submission file.')
            else:
                print('\nCould not run simulation or create submission file because example influencers file '
                    'was not found or failed validation.')

    print('\n--- End of Simulation Script ---')
