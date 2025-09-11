import argparse
from pprint import pprint
import pdb
import csv
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler

try:
    from utils import *
    from models import *
    from Load import *
    from loss import *
except:
    from src.utils import *
    from src.models import *
    from src.Load import *
    from src.loss import *


class MMEADataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class Collator_base(object):
    def __init__(self, args):
        self.args = args

    def __call__(self, batch):
        # pdb.set_trace()

        return np.array(batch)


class CDMEA:

    def __init__(self):

        self.ent2id_dict = None
        self.ills = None
        self.triples = None
        self.r_hs = None
        self.r_ts = None
        self.ids = None
        self.left_ents = None
        self.right_ents = None

        self.img_features = None
        self.rel_features = None
        self.att_features = None
        self.char_features = None
        self.name_features = None
        self.ent_vec = None  # entity embedding

        self.left_non_train = None
        self.right_non_train = None
        self.ENT_NUM = None
        self.REL_NUM = None
        self.adj = None
        self.train_ill = None
        self.test_ill_ = None
        self.test_ill = None
        self.test_left = None
        self.test_right = None

        # model
        self.multimodal_encoder = None
        self.weight_raw = None
        self.rel_fc = None
        self.att_fc = None
        self.img_fc = None
        self.char_fc = None
        self.shared_fc = None

        self.gcn_pro = None
        self.rel_pro = None
        self.attr_pro = None
        self.img_pro = None
        self.input_dim = None
        self.entity_emb = None
        self.input_idx = None
        self.n_units = None
        self.n_heads = None
        self.cross_graph_model = None
        self.params = None
        self.optimizer = None

        self.criterion_unimodal = None
        self.criterion_joint = None

        self.multi_loss_layer = None
        self.align_multi_loss_layer = None
        self.fusion = None

        self.parser = argparse.ArgumentParser()
        self.args = self.parse_options(self.parser)

        self.set_seed(self.args.seed, self.args.cuda)

        self.device = torch.device(
            "cuda" if self.args.cuda and torch.cuda.is_available() else "cpu"
        )

        self.scaler = GradScaler()
        # get data ids/features etc.
        self.init_data()

        # initialize model
        self.init_model()
        self.best_hit_1 = 0.0
        self.best_epoch = 0
        self.best_data_list = []
        self.best_to_write = []
        self.best_model_state_dict = None
        self.print_summary()
        self.best_weight = 0
        self.dyn_link = {}
        self.fusion_score_func = torch.nn.LogSigmoid()

    @staticmethod
    def parse_options(parser):
        parser.add_argument(
            "--file_dir",
            type=str,
            default="data/DBP15K/zh_en",
            required=False,
            help="input dataset file directory, ('data/DBP15K/zh_en', 'data/DWY100K/dbp_wd')",
        )
        parser.add_argument("--rate", type=float, default=0.3, help="training set rate")

        parser.add_argument(
            "--cuda",
            action="store_true",
            default=True,
            help="whether to use cuda or not",
        )
        parser.add_argument("--seed", type=int, default=2021, help="random seed")
        parser.add_argument(
            "--epochs", type=int, default=1000, help="number of epochs to train"
        )
        parser.add_argument("--check_point", type=int, default=100, help="check point")
        parser.add_argument(
            "--hidden_units",
            type=str,
            default="128,128,128",
            help="hidden units in each hidden layer(including in_dim and out_dim), splitted with comma",
        )
        parser.add_argument(
            "--heads",
            type=str,
            default="2,2",
            help="heads in each gat layer, splitted with comma",
        )
        parser.add_argument(
            "--instance_normalization",
            action="store_true",
            default=False,
            help="enable instance normalization",
        )
        parser.add_argument(
            "--lr", type=float, default=0.005, help="initial learning rate"
        )
        parser.add_argument(
            "--weight_decay",
            type=float,
            default=0,
            help="weight decay (L2 loss on parameters)",
        )
        parser.add_argument(
            "--dropout", type=float, default=0.0, help="dropout rate for layers"
        )
        parser.add_argument(
            "--attn_dropout",
            type=float,
            default=0.0,
            help="dropout rate for gat layers",
        )
        parser.add_argument(
            "--dist", type=int, default=2, help="L1 distance or L2 distance. ('1', '2')"
        )
        parser.add_argument(
            "--csls", action="store_true", default=False, help="use CSLS for inference"
        )
        parser.add_argument("--csls_k", type=int, default=10, help="top k for csls")
        parser.add_argument(
            "--il", action="store_true", default=False, help="Iterative learning?"
        )
        parser.add_argument(
            "--semi_learn_step",
            type=int,
            default=10,
            help="If IL, what's the update step?",
        )
        parser.add_argument(
            "--il_start", type=int, default=500, help="If Il, when to start?"
        )
        parser.add_argument(
            "--il_stop", type=int, default=1000, help="If Il, when to stop?"
        )
        parser.add_argument("--bsize", type=int, default=7500, help="batch size")
        parser.add_argument("--unsup", action="store_true", default=False)
        parser.add_argument("--unsup_mode", type=str, default="img", help="unsup mode")
        parser.add_argument("--unsup_k", type=int, default=1000, help="|visual seed|")
        parser.add_argument(
            "--with_weight",
            type=int,
            default=1,
            help="Whether to weight the fusion of different " "modal features",
        )
        parser.add_argument(
            "--attr_dim",
            type=int,
            default=100,
            help="the hidden size of attr and rel features",
        )
        parser.add_argument(
            "--img_dim", type=int, default=100, help="the hidden size of img feature"
        )
        parser.add_argument(
            "--name_dim", type=int, default=100, help="the hidden size of name feature"
        )
        parser.add_argument(
            "--char_dim", type=int, default=100, help="the hidden size of char feature"
        )

        parser.add_argument(
            "--w_gcn", action="store_false", default=True, help="with gcn features"
        )
        parser.add_argument(
            "--w_rel", action="store_false", default=True, help="with rel features"
        )
        parser.add_argument(
            "--w_attr", action="store_false", default=True, help="with attr features"
        )
        parser.add_argument(
            "--w_name", action="store_false", default=True, help="with name features"
        )
        parser.add_argument(
            "--w_char", action="store_false", default=True, help="with char features"
        )
        parser.add_argument(
            "--w_img", action="store_false", default=True, help="with img features"
        )
        parser.add_argument(
            "--structure_encoder",
            type=str,
            default="gat",
            help="the encoder of structure view, " "[gcn|gat]",
        )
        parser.add_argument("--tau", type=float, default=0.1, help="the temperature factor of contrastive loss")
        parser.add_argument(
            "--inner_view_num", type=int, default=4, help="the number of inner view"
        )
        parser.add_argument(
            "--zoom", type=float, default=0.1, help="narrow the range of losses"
        )
        parser.add_argument("--reduction", type=str, default="mean", help="[sum|mean]")
        parser.add_argument(
            "--use_multi_loss",
            action="store_true",
            default=False,
            help="use_multi_loss",
        )
        parser.add_argument(
            "--use_scheduler", action="store_true", default=False, help="use_scheduler"
        )
        parser.add_argument(
            "--scheduler_gamma", type=float, default=0.98, help="scheduler_gamma"
        )
        parser.add_argument(
            "--use_scheduler_cos",
            action="store_true",
            default=False,
            help="use_scheduler_cos",
        )
        parser.add_argument(
            "--num_warmup_steps", type=int, default=200, help="num_warmup_steps"
        )
        parser.add_argument(
            "--num_training_steps", type=int, default=1000, help="num_training_steps"
        )
        parser.add_argument(
            "--use_project_head",
            action="store_true",
            default=False,
            help="use projection head",
        )
        parser.add_argument(
            "--save_path", type=str, default="save_pkl", help="save path"
        )
        parser.add_argument(
            "--pred_name", type=str, default="pred.txt", help="pred name"
        )
        parser.add_argument(
            "--save_model", action="store_true", default=False, help="save_model"
        )
        parser.add_argument(
            "--only_test", action="store_true", default=False, help="only_test model"
        )
        parser.add_argument(
            "--load_model_name", type=str, default="", help="load_model_name"
        )

        parser.add_argument(
            "--img_dp_ratio", type=float, default=1.0, help="image dropout ratio"
        )
        parser.add_argument(
            "--only_joint_loss",
            action="store_true",
            default=False,
            help="only_joint_loss",
        )
        parser.add_argument(
            "--only_unimodal_loss",
            action="store_true",
            default=False,
            help="only_unimodal_loss",
        )
        parser.add_argument(
            "--gph_no_proxy", action="store_true", default=False, help="Gph_no_proxy"
        )
        parser.add_argument("--fusion_id", type=int, default=10, help="the fusion id")
        parser.add_argument(
            "--debais_modal_id", type=int, default=0, help="the debias modal id"
        )
        parser.add_argument(
            "--distance_threshold", type=float, default=1.0, help="distance_threshold"
        )
        parser.add_argument(
            "--cf_semi_id", type=int, default=0, help="cf supervised id"
        )
        parser.add_argument("--workers", type=int, default=8)
        parser.add_argument("--clip", type=float, default=1.0, help="gradient clipping")
        parser.add_argument("--accumulation_steps", type=int, default=1)
        parser.add_argument("--csls_sim", type=int, default=1)
        parser.add_argument("--test_use_sim", type=int, default=1)
        parser.add_argument(
            "--sim_fusion_mode", type=str, default="sum", help="[sum|mean]"
        )
        parser.add_argument("--train_use_CDI_loss", type=int, default=0)
        parser.add_argument("--judge_type", type=int, default=0)
        parser.add_argument(
            "--use_CDI", action="store_true", default=False, help="use_CDI"
        )
        parser.add_argument("--cf_beta", type=float, default=0.2, help="cf_beta")

        return parser.parse_args()

    @staticmethod
    def set_seed(seed, cuda=True):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if cuda and torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

    def print_summary(self):
        print("-----CDMEA begin:-----")

    def init_data(self):
        lang_list = [1, 2]
        file_dir = self.args.file_dir
        device = self.device
        adj_matrix, r_index, r_val, adj_features, rel_features = load_data_dual(
            file_dir
        )
        adj_matrix = np.stack(adj_matrix.nonzero(), axis=1)
        rel_matrix, rel_val = (
            np.stack(rel_features.nonzero(), axis=1),
            rel_features.data,
        )
        ent_matrix, ent_val = (
            np.stack(adj_features.nonzero(), axis=1),
            adj_features.data,
        )

        self.node_size = adj_features.shape[0]
        self.rel_size = rel_features.shape[1]
        self.triple_size = len(adj_matrix)
        self.adj_matrix = torch.from_numpy(np.transpose(adj_matrix))
        self.rel_matrix = torch.from_numpy(np.transpose(rel_matrix))
        self.ent_matrix = torch.from_numpy(np.transpose(ent_matrix))
        self.r_index = torch.from_numpy(np.transpose(r_index))
        self.r_val = torch.from_numpy(r_val)
        self.ent2id_dict, self.ills, self.triples, self.r_hs, self.r_ts, self.ids = (
            read_raw_data(file_dir, lang_list)
        )
        e1 = os.path.join(file_dir, "ent_ids_1")
        e2 = os.path.join(file_dir, "ent_ids_2")
        self.left_ents = get_ids(e1)
        self.right_ents = get_ids(e2)
        self.ENT_NUM = len(self.ent2id_dict)
        self.REL_NUM = len(self.r_hs)
        np.random.shuffle(self.ills)
        if abs(1.0 - self.args.img_dp_ratio) > 1e-3:
            self.img_features = load_img_features_dropout(
                self.ENT_NUM, file_dir, self.args.img_dp_ratio
            )
        else:
            self.img_features = load_img_features(self.ENT_NUM, file_dir)
        self.img_features = F.normalize(torch.Tensor(self.img_features).to(device))
        self.train_ill = np.array(
            self.ills[: int(len(self.ills) // 1 * self.args.rate)], dtype=np.int32
        )
        self.test_ill_ = self.ills[int(len(self.ills) // 1 * self.args.rate) :]
        self.test_ill = np.array(self.test_ill_, dtype=np.int32)

        self.test_left = torch.LongTensor(self.test_ill[:, 0].squeeze()).to(device)
        self.test_right = torch.LongTensor(self.test_ill[:, 1].squeeze()).to(device)

        self.left_non_train = list(
            set(self.left_ents) - set(self.train_ill[:, 0].tolist())
        )
        self.right_non_train = list(
            set(self.right_ents) - set(self.train_ill[:, 1].tolist())
        )
        self.rel_features = load_relation(self.ENT_NUM, self.triples, 1000)
        self.rel_features = torch.Tensor(self.rel_features).to(device)
        a1 = os.path.join(file_dir, "training_attrs_1")
        a2 = os.path.join(file_dir, "training_attrs_2")
        self.att_features = load_attr([a1, a2], self.ENT_NUM, self.ent2id_dict, 1000)
        self.att_features = torch.Tensor(self.att_features).to(device)
        self.adj = get_adjr(self.ENT_NUM, self.triples, norm=True)
        self.adj = self.adj.to(self.device)
        self.train_set = MMEADataset(self.train_ill)
        self.train_ill = self.train_set.data
        self.dataloader_init(train_set=self.train_set)
        self.il_start = self.args.il_start
        if self.args.il_stop < self.args.epochs:
            self.il_stop = self.args.il_stop
        else:
            self.il_stop = self.args.epochs

    def dataloader_init(self, train_set=None):
        bs = self.args.bsize
        collator = Collator_base(self.args)
        self.args.workers = min([os.cpu_count(), self.args.bsize, self.args.workers])
        if train_set is not None:
            self.train_dataloader = self._dataloader(train_set, bs, collator)

    def _dataloader(self, train_set, batch_size, collator):
        train_dataloader = DataLoader(
            train_set,
            num_workers=self.args.workers,
            persistent_workers=True,  # True
            shuffle=(self.args.only_test == 0),
            # drop_last=(self.args.only_test == 0),
            drop_last=False,
            batch_size=batch_size,
            collate_fn=collator,
        )
        return train_dataloader


    def init_model(self):
        img_dim = self.img_features.shape[1]
        char_dim = (
            self.char_features.shape[1] if self.char_features is not None else 100
        )

        self.multimodal_encoder = MultiModalEncoderDualNew(
            args=self.args,
            ent_num=self.node_size,
            rel_size=self.rel_size,
            triple_size=self.triple_size,
            img_feature_dim=img_dim,
            img_features=self.img_features,
            rel_features=self.rel_features,
            att_features=self.att_features,
            adj_matrix=self.adj_matrix.to(self.device),
            r_index=self.r_index.to(self.device),
            r_val=self.r_val.to(self.device),
            rel_matrix=self.rel_matrix.to(self.device),
            ent_matrix=self.ent_matrix.to(self.device),
            char_feature_dim=char_dim,
            use_project_head=self.args.use_project_head,
        ).to(self.device)

        self.params = [{"params": list(self.multimodal_encoder.parameters())}]
        total_params = sum(
            p.numel() for p in self.multimodal_encoder.parameters() if p.requires_grad
        )

        self.optimizer = optim.AdamW(
            self.params, lr=self.args.lr, weight_decay=self.args.weight_decay
        )

    def semi_supervised_learning(self):
        with torch.no_grad():
            gph_emb, img_emb, rel_emb, att_emb, joint_emb = self.multimodal_encoder.joint_emb_generate(only_joint=False)
            emb_list = [gph_emb, img_emb, rel_emb, att_emb, joint_emb]
            gph_distance, img_distance, rel_distance, att_distance, joint_distance = self.multimodal_encoder.joint_emb_dis_generate(emb_list, self.left_non_train, self.right_non_train, only_joint=False)            
            distance = joint_distance - self.args.cf_beta * img_distance
            preds_l = torch.argmin(distance, dim=1).cpu().numpy().tolist()
            preds_r = torch.argmin(distance.t(), dim=1).cpu().numpy().tolist()
        return preds_l, preds_r

    def train(self):
        print("[start training...] ")
        t_total = time.time()
        new_links = []

        bsize = self.args.bsize
        device = self.device
        self.step = 1

        self.input_idx = torch.LongTensor(np.arange(self.ENT_NUM)).to(device)

        for epoch in range(self.args.epochs):
            if epoch >= self.il_start and epoch <= self.il_stop:
                if self.args.il:
                    self.step = 1
                    self.optimizer = optim.AdamW(self.params, lr=self.args.lr / 5)
            t_epoch = time.time()

            self.multimodal_encoder.train()
            loss_sum_all = 0.0
            accumulation_steps = self.args.accumulation_steps
            for batch in self.train_dataloader:
                self.optimizer.zero_grad()
                loss_all, output = self.multimodal_encoder(batch)
                loss_all = loss_all / accumulation_steps
                self.scaler.scale(loss_all).backward()
                self.step += 1
                loss_sum_all += loss_all.item()
                if self.step % accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.multimodal_encoder.parameters(), self.args.clip
                    )
                    scale = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    skip_lr_sched = scale > self.scaler.get_scale()
                    if not skip_lr_sched:
                        # scheduler setting
                        pass
                        if self.args.use_scheduler or self.args.use_scheduler_cos:
                            self.scheduler.step()
                    self.multimodal_encoder.zero_grad(set_to_none=True)

            if (
                epoch >= self.il_start
                and epoch <= self.il_stop
                and (epoch + 1) % self.args.semi_learn_step == 0
                and self.args.il
            ):
                if self.args.fusion_id >= 10:
                    preds_l, preds_r = self.semi_supervised_learning()
                if (epoch + 1) % (
                    self.args.semi_learn_step * 10
                ) == self.args.semi_learn_step:
                    new_links = [
                        (self.left_non_train[i], self.right_non_train[p])
                        for i, p in enumerate(preds_l)
                        if preds_r[p] == i
                    ]
                else:
                    new_links = [
                        (self.left_non_train[i], self.right_non_train[p])
                        for i, p in enumerate(preds_l)
                        if (preds_r[p] == i)
                        and (
                            (self.left_non_train[i], self.right_non_train[p])
                            in new_links
                        )
                    ]
            if (
                epoch >= self.il_start
                and epoch <= self.il_stop
                and (epoch + 1) % (self.args.semi_learn_step * 10) == 0
                and len(new_links) != 0
                and self.args.il
            ):
                if self.args.cf_semi_id == 2:
                    new_links.sort(key=lambda x: x[2])
                    half_length = len(new_links) // 2
                    final_new_links = new_links[:half_length]
                    new_links_elect = [
                        (left, right) for left, right, dist in final_new_links
                    ]
                else:
                    new_links_elect = new_links
                self.train_ill = np.vstack((self.train_ill, np.array(new_links_elect)))
                num_true = len([nl for nl in new_links_elect if nl in self.test_ill_])
                for nl in new_links_elect:
                    self.left_non_train.remove(nl[0])
                    self.right_non_train.remove(nl[1])
                new_links = []
                self.train_set = MMEADataset(self.train_ill)
                self.dataloader_init(train_set=self.train_set)
            if (epoch + 1) % self.args.check_point == 0:
                print("\n[epoch {:d}] checkpoint!".format(epoch))
                if self.args.fusion_id >= 10:
                    self.test_use_CDI_inference(epoch)
                else:
                    self.test(epoch)
        print("[optimization finished!]")
        print("[total time elapsed: {:.4f} s]".format(time.time() - t_total))

    def _compute_distance(self, final_emb):
        if self.args.dist == 2:
            return pairwise_distances(
                final_emb[self.test_left], final_emb[self.test_right]
            )
        elif self.args.dist == 1:
            return torch.FloatTensor(
                scipy.spatial.distance.cdist(
                    final_emb[self.test_left].cpu().data.numpy(),
                    final_emb[self.test_right].cpu().data.numpy(),
                    metric="cityblock",
                )
            )
        else:
            raise NotImplementedError

    def _initialize_to_write_list(self):
        to_write = []
        to_write.append(
            [
                "idx",
                "rank",
                "query_id",
                "gt_id",
                "ret1",
                "ret2",
                "ret3",
                "v1",
                "v2",
                "v3",
            ]
        )
        return to_write

    def _calculate_l2r_metrics(
        self, distance, to_write, mean_l2r, mrr_l2r, acc_l2r, top_k, is_descending=False
    ):
        test_left_np = self.test_left.cpu().numpy()
        test_right_np = self.test_right.cpu().numpy()
        for idx in range(self.test_left.shape[0]):
            values, indices = torch.sort(distance[idx, :], descending=is_descending)
            rank = (indices == idx).nonzero().squeeze().item()
            mean_l2r += rank + 1
            mrr_l2r += 1.0 / (rank + 1)
            for i in range(len(top_k)):
                if rank < top_k[i]:
                    acc_l2r[i] += 1
            indices = indices.cpu().numpy()
            to_write.append(
                [
                    idx,
                    rank,
                    test_left_np[idx],
                    test_right_np[idx],
                    test_right_np[indices[0]],
                    test_right_np[indices[1]],
                    test_right_np[indices[2]],
                    round(values[0].item(), 4),
                    round(values[1].item(), 4),
                    round(values[2].item(), 4),
                ]
            )
        return mean_l2r, mrr_l2r, acc_l2r, to_write

    def _calculate_r2l_metrics(
        self, distance, mean_r2l, mrr_r2l, acc_r2l, top_k, is_descending=False
    ):
        for idx in range(self.test_right.shape[0]):
            _, indices = torch.sort(distance[:, idx], descending=is_descending)
            rank = (indices == idx).nonzero().squeeze().item()
            mean_r2l += rank + 1
            mrr_r2l += 1.0 / (rank + 1)
            for i in range(len(top_k)):
                if rank < top_k[i]:
                    acc_r2l[i] += 1
        return mean_r2l, mrr_r2l, acc_r2l

    def _update_best_results(self, epoch, acc_l2r, mean_l2r, mrr_l2r, to_write):
        if acc_l2r[0] > self.best_hit_1:
            self.best_hit_1 = acc_l2r[0]
            self.best_epoch = epoch
            # hits@1, hits@10, MRR, MR
            self.best_data_list = [
                acc_l2r[0],
                acc_l2r[1],
                mrr_l2r,
                mean_l2r,
            ]
            import copy

            self.best_to_write = copy.deepcopy(to_write)
            self.best_model_state_dict = self.multimodal_encoder.state_dict()

    def _save_results(self):
        pred_name = self.args.pred_name
        save_path = os.path.join(self.args.save_path, pred_name)
        if not os.path.exists(save_path):
            os.mkdir(save_path)
        with open(os.path.join(save_path, f"{pred_name}.txt"), "w") as f:
            wr = csv.writer(f, dialect="excel")
            wr.writerows(self.best_to_write)

    def _print_results(
        self,
        epoch,
        t_test,
        top_k,
        acc_l2r,
        mean_l2r,
        mrr_l2r,
        acc_r2l,
        mean_r2l,
        mrr_r2l,
    ):
        print(
            f"l2r: acc of top {top_k} = {acc_l2r}, mr = {mean_l2r:.3f}, mrr = {mrr_l2r:.3f}, time = {time.time() - t_test:.4f} s "
        )
        print(
            f"r2l: acc of top {top_k} = {acc_r2l}, mr = {mean_r2l:.3f}, mrr = {mrr_r2l:.3f}, time = {time.time() - t_test:.4f} s\n"
        )

        if epoch + 1 == self.args.epochs:
            self._save_results()

    def calc_inference_res(self, distance, epoch, t_test, top_k, is_descending):
        acc_l2r = np.zeros((len(top_k)), dtype=np.float32)
        acc_r2l = np.zeros((len(top_k)), dtype=np.float32)
        mean_l2r, mean_r2l, mrr_l2r, mrr_r2l = 0., 0., 0., 0.

        to_write = self._initialize_to_write_list()

        mean_l2r, mrr_l2r, acc_l2r, to_write = self._calculate_l2r_metrics(distance, to_write, mean_l2r, mrr_l2r, acc_l2r, top_k,is_descending)
        mean_r2l, mrr_r2l, acc_r2l = self._calculate_r2l_metrics(distance, mean_r2l, mrr_r2l, acc_r2l, top_k, is_descending)

        mean_l2r /= self.test_left.size(0)
        mean_r2l /= self.test_right.size(0)
        mrr_l2r /= self.test_left.size(0)
        mrr_r2l /= self.test_right.size(0)
        for i in range(len(top_k)):
            acc_l2r[i] = round(acc_l2r[i] / self.test_left.size(0), 4)
            acc_r2l[i] = round(acc_r2l[i] / self.test_right.size(0), 4)

        self._update_best_results(epoch, acc_l2r, mean_l2r, mrr_l2r, to_write)

        self._print_results(epoch, t_test, top_k, acc_l2r, mean_l2r, mrr_l2r, acc_r2l, mean_r2l, mrr_r2l)        

    def test_use_CDI_inference(self, epoch):
        with torch.no_grad():
            t_test = time.time()
            self.multimodal_encoder.eval()
            gph_emb, img_emb, rel_emb, att_emb, joint_emb = (
                self.multimodal_encoder.joint_emb_generate(only_joint=False)
            )
            emb_list = [gph_emb, img_emb, rel_emb, att_emb, joint_emb]
            gph_distance, img_distance, rel_distance, att_distance, joint_distance = (
                self.multimodal_encoder.joint_emb_dis_generate(
                    emb_list, self.test_left, self.test_right, only_joint=False
                )
            )
            is_descending = False
            top_k = [1, 10, 50]
            distance = joint_distance - self.args.cf_beta * img_distance
            self.calc_inference_res(distance, epoch, t_test, top_k, is_descending)
            gc.collect()


if __name__ == "__main__":
    model = CDMEA()
    if model.args.only_test:
        if len(model.args.load_model_name) < 1:
            print("Lack of load_model_name!")
        else:
            model.test_use_CDI_inference(model.args.epochs - 1)
    else:
        model.train()
