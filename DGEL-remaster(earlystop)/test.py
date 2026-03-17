# -*- coding: utf-8 -*
'''
This is evaluating code of DGEL.
'''

from library_data import *
from library_models import *
import datetime

# Set Seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# Initialize Parameters
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default="wikipedia", help='Name of the dataset')
parser.add_argument('--model', default="DGEL", help='Name of the model')
parser.add_argument('--embedding_dim', default=128, type=int, help='Number of dimensions of the dynamic embedding')
parser.add_argument('--sample_length', type=int, default=100, help='sample length')
parser.add_argument('--train_proportion', default=0.8, type=float, help='Fraction of interactions (from the beginning) that are used for training.The next 10% are used for validation and the next 10% for testing')
parser.add_argument('--gpu', default=-1, type=str, help='ID of the gpu to run on. If set to -1 (default), the GPU with most free memory will be chosen.')
args = parser.parse_args()

final_embedding_dim = args.embedding_dim

args.datapath = "data/%s.csv" % args.dataset
if args.train_proportion > 0.8:
    sys.exit('Training sequence proportion cannot be greater than 0.8.')

# Set your GPU here
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

if not os.path.exists('results/'):
    os.makedirs('results/')
output_fname = 'results/prediction_on_test_%s_%s_size%d_sample%d.txt' % (args.dataset, args.model, args.embedding_dim, args.sample_length)

# Load Data
[user2id, user_sequence_id, user_timediffs_sequence, user_previous_itemid_sequence,
 item2id, item_sequence_id, item_timediffs_sequence,
 timestamp_sequence, feature_sequence, timedifference_sequence_for_adj] = load_network(args)
num_interactions = len(user_sequence_id)
num_features = len(feature_sequence[0])
num_users = len(user2id)
num_items = len(item2id) + 1

print("***** Dataset statistics:\n  %d users\n  %d items\n  %d interactions *****\n" % (num_users, num_items, num_interactions))

# Set training, validation and test boundaries
train_end_idx = validation_start_idx = int(num_interactions * args.train_proportion)
test_start_idx = int(num_interactions * (args.train_proportion + 0.1))
test_end_idx = int(num_interactions * (args.train_proportion + 0.2))

# Initialize model and parameters
model = DGEL(args, num_features, num_users, num_items, final_embedding_dim).cuda()

'''
We don't re-train our model during the test stage to keep consistency with the real-time online scenarios.
This avoids touching ground truth from test data and future information.
The same setting is adopted for all baseline methods.
'''

# Load Trained Model
model, user_embeddings, item_embeddings, user_adj, item_adj, \
user_timestamp_for_adj, item_timestamp_for_adj, user_embeddings_timeseries, \
item_embeddings_timeseries, train_end_idx_training = load_model(model, args, 'best')

item_embedding_static = Variable(torch.eye(num_items).cuda())
user_embedding_static = Variable(torch.eye(num_users).cuda())

if train_end_idx != train_end_idx_training:
    sys.exit('Training proportion during training and testing are different. Aborting.')

print("***** Evaluating the model on the test set (no t-batching) *****")
print('start time:', datetime.datetime.now())
performance_dict = dict()
performance_dict['test'] = eval_model(args, model, user_embeddings, item_embeddings, user_embedding_static, item_embedding_static, 
            user_adj, item_adj,user_timestamp_for_adj, item_timestamp_for_adj, test_start_idx, test_end_idx,
            
            num_users, num_items, user_sequence_id, item_sequence_id, feature_sequence,
            user_timediffs_sequence, item_timediffs_sequence, timestamp_sequence, timedifference_sequence_for_adj, user_previous_itemid_sequence)

print('end time:', datetime.datetime.now())
# Print and save performance
fw = open(output_fname, "a")
metrics = ['Mean Reciprocal Rank', 'Recall@1', 'Recall@5', 'Recall@10', 'NDCG@1', 'NDCG@5', 'NDCG@10']

print('\n***** Test performance of best epoch *****\n')
fw.write('\n***** Test performance of best epoch *****\n')
for i in range(len(metrics)):
    print(metrics[i] + ': ' + str(performance_dict['test'][i]))
    fw.write("Test: " + metrics[i] + ': ' + str(performance_dict['test'][i]) + "\n")

fw.flush()
fw.close()



