import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from torch_scatter import scatter_sum

try:
    from utils import *
    from layers import *
    from loss import *
except:
    from src.utils import *
    from src.layers import *
    from src.loss import *


def cosine_sim(im, s):
    return im.mm(s.t())


def l2norm(X):
    norm = torch.pow(X, 2).sum(dim=1, keepdim=True).sqrt()
    a = norm.expand_as(X) + 1e-8
    X = torch.div(X, a)
    return X


class MultiModalAttnFusion(nn.Module):
    def __init__(self, modal_num, with_weight=1):
        super().__init__()
        self.modal_num = modal_num
        self.requires_grad = True if with_weight > 0 else False
        self.weight = nn.Parameter(
            torch.ones((self.modal_num, 1)), requires_grad=self.requires_grad
        )

    def forward(self, embs):
        assert len(embs) == self.modal_num
        weight_norm = F.softmax(self.weight, dim=0)
        embs = [
            weight_norm[idx] * F.normalize(embs[idx])
            for idx in range(self.modal_num)
            if embs[idx] is not None
        ]
        joint_emb = torch.cat(embs, dim=1)
        return joint_emb



class RRGAT(nn.Module):
    def __init__(
        self,
        node_size,
        rel_size,
        triple_size,
        node_dim,
        depth=1,
        attn_heads=1,
        attn_heads_reduction="concat",
        use_bias=False,
    ):
        super(RRGAT, self).__init__()

        self.node_size = node_size
        self.rel_size = rel_size
        self.triple_size = triple_size
        self.node_dim = node_dim
        self.attn_heads = attn_heads
        self.attn_heads_reduction = attn_heads_reduction
        self.activation = torch.nn.Tanh()
        self.use_bias = use_bias
        self.depth = depth
        self.attn_kernels = nn.ParameterList()

        for l in range(self.depth):
            attn_kernel = torch.nn.Parameter(
                data=torch.empty(self.node_dim, 1, dtype=torch.float32)
            )
            nn.init.xavier_uniform_(attn_kernel)
            self.attn_kernels.append(attn_kernel)

    def forward(self, inputs):
        outputs = []
        features = inputs[0]
        rel_emb = inputs[1]
        adj = inputs[2]
        r_index = inputs[3]
        r_val = inputs[4]

        features = self.activation(features)
        outputs.append(features)

        for l in range(self.depth):
            attention_kernel = self.attn_kernels[l]
            tri_rel = torch.sparse_coo_tensor(
                indices=r_index,
                values=r_val,
                size=[self.triple_size, self.rel_size],
                dtype=torch.float32,
            )

            tri_rel = torch.sparse.mm(tri_rel, rel_emb)

            neighs = features[adj[1, :].long()]

            tri_rel = F.normalize(tri_rel, dim=1, p=2)
            neighs = (
                neighs - 2 * torch.sum(neighs * tri_rel, dim=1, keepdim=True) * tri_rel
            )

            att = torch.squeeze(torch.mm(tri_rel, attention_kernel), dim=-1)
            att = torch.sparse_coo_tensor(
                indices=adj, values=att, size=[self.node_size, self.node_size]
            )
            att = torch.sparse.softmax(att, dim=1)

            new_features = scatter_sum(
                src=neighs * torch.unsqueeze(att.coalesce().values(), dim=-1),
                dim=0,
                index=adj[0, :].long(),
            )

            features = self.activation(new_features)
            outputs.append(features)

        outputs = torch.cat(outputs, dim=-1)

        final_outputs = outputs

        return final_outputs


class MultiModalEncoderDualNew(nn.Module):
    def __init__(
        self,
        args,
        ent_num,
        rel_size,
        triple_size,
        img_feature_dim,
        img_features,
        rel_features,
        att_features,
        adj_matrix,
        r_index,
        r_val,
        rel_matrix,
        ent_matrix,
        char_feature_dim=None,
        use_project_head=False,
        left_ents=None,
        right_ents=None,
    ):
        super(MultiModalEncoderDualNew, self).__init__()

        self.args = args
        attr_dim = self.args.attr_dim
        img_dim = self.args.img_dim

        self.img_features = img_features
        self.rel_features = rel_features
        self.att_features = att_features
        self.device = torch.device(
            "cuda" if self.args.cuda and torch.cuda.is_available() else "cpu"
        )

        self.ENT_NUM = ent_num
        self.use_project_head = use_project_head

        self.n_units = [int(x) for x in self.args.hidden_units.strip().split(",")]
        self.n_heads = [int(x) for x in self.args.heads.strip().split(",")]
        self.input_dim = int(self.args.hidden_units.strip().split(",")[0])

        self.rel_fc = nn.Linear(1000, attr_dim)
        self.att_fc = nn.Linear(1000, attr_dim)
        self.img_fc = nn.Linear(img_feature_dim, img_dim)

        self.left_ents = left_ents
        self.right_ents = right_ents
        self.cf_gph_emb = None
        self.criterion_unimodal = InfoNCE_loss(
            device=self.device, temperature=self.args.tau
        )
        self.criterion_joint = InfoNCE_loss(
            device=self.device, temperature=self.args.tau
        )

        self.node_hidden = self.input_dim
        self.rel_hidden = self.input_dim
        self.node_size = ent_num
        self.rel_size = rel_size
        self.triple_size = triple_size
        self.depth = 2
        self.adj_list = adj_matrix
        self.r_index = r_index
        self.r_val = r_val
        self.rel_adj = rel_matrix
        self.ent_adj = ent_matrix
        self.dropout = nn.Dropout(args.dropout)

        self.ent_embedding = nn.Embedding(self.node_size, self.node_hidden)
        self.rel_embedding = nn.Embedding(self.rel_size, self.rel_hidden)
        # self.rel_fc_dual = nn.Linear(self.rel_size, self.rel_hidden)
        nn.init.xavier_uniform_(self.ent_embedding.weight)
        nn.init.xavier_uniform_(self.rel_embedding.weight)
        if self.args.gph_no_proxy:
            self.e_encoder = RRGAT(
                node_size=self.node_size,
                rel_size=self.rel_size,
                triple_size=self.triple_size,
                node_dim=self.node_hidden,
                depth=self.depth,
                use_bias=True,
            )
            self.r_encoder = RRGAT(
                node_size=self.node_size,
                rel_size=self.rel_size,
                triple_size=self.triple_size,
                node_dim=self.node_hidden,
                depth=self.depth,
                use_bias=True,
            )
        if self.args.fusion_id == 10:
            self.fusion = MultiModalAttnFusion(
                modal_num=self.args.inner_view_num, with_weight=self.args.with_weight
            )
        self.fusion_score_func = torch.nn.LogSigmoid()

    def avg(self, adj, emb, size: int):
        adj = torch.sparse_coo_tensor(
            indices=adj,
            values=torch.ones_like(adj[0, :], dtype=torch.float32),
            size=[self.node_size, size],
        )
        adj = torch.sparse.softmax(adj, dim=1)
        return torch.sparse.mm(adj, emb)

    def gcn_forward_gph_img(self, origin_img_features):
        ent_feature = self.avg(self.ent_adj, self.ent_embedding.weight, self.node_size)
        img_feature = self.img_fc(origin_img_features)
        opt = [self.rel_embedding.weight, self.adj_list, self.r_index, self.r_val]
        out_feature = torch.cat(
            [self.e_encoder([ent_feature] + opt), self.r_encoder([img_feature] + opt)],
            dim=-1,
        )
        out_feature = self.dropout(out_feature)

        return out_feature

    def uni_modal_sim_loss(
        self, gph_distance, img_distance, rel_distance, att_distance, train_ill
    ):

        loss_GCN = (
            self.criterion_unimodal(gph_distance, train_ill)
            if gph_distance is not None
            else 0
        )
        loss_rel = (
            self.criterion_unimodal(rel_distance, train_ill)
            if rel_distance is not None
            else 0
        )
        loss_att = (
            self.criterion_unimodal(att_distance, train_ill)
            if att_distance is not None
            else 0
        )
        loss_img = (
            self.criterion_unimodal(img_distance, img_distance)
            if img_distance is not None
            else 0
        )
        if self.args.use_multi_loss:
            total_loss = self.multi_loss_layer([loss_GCN, loss_rel, loss_att, loss_img])
        else:
            total_loss = loss_GCN + loss_rel + loss_att + loss_img

        return total_loss

    def joint_modal_sim_loss(self, joint_distance, train_ill):

        total_loss = (
            self.criterion_joint(joint_distance, train_ill)
            if joint_distance is not None
            else 0
        )
        return total_loss

    def uni_modal_loss(self, gph_emb, rel_emb, att_emb, img_emb, train_ill):

        loss_GCN = (
            self.criterion_unimodal(gph_emb, train_ill) if gph_emb is not None else 0
        )
        loss_rel = (
            self.criterion_unimodal(rel_emb, train_ill) if rel_emb is not None else 0
        )
        loss_att = (
            self.criterion_unimodal(att_emb, train_ill) if att_emb is not None else 0
        )
        loss_img = (
            self.criterion_unimodal(img_emb, train_ill) if img_emb is not None else 0
        )
        if self.args.use_multi_loss:
            total_loss = self.multi_loss_layer([loss_GCN, loss_rel, loss_att, loss_img])
        else:
            total_loss = loss_GCN + loss_rel + loss_att + loss_img

        return total_loss

    def joint_modal_loss(self, joint_emb, train_ill):

        total_loss = (
            self.criterion_joint(joint_emb, train_ill) if joint_emb is not None else 0
        )
        return total_loss

    def joint_emb_generate(self, only_joint=True):
        img_emb = self.img_fc(self.img_features)
        rel_emb = self.rel_fc(self.rel_features)
        att_emb = self.att_fc(self.att_features)
        if self.args.structure_encoder == "RRGAT-gphimg":
            gph_emb = self.gcn_forward_gph_img(self.img_features)
        joint_emb = self.fusion([gph_emb, img_emb, att_emb, rel_emb])
        if only_joint:
            return joint_emb
        else:
            return gph_emb, img_emb, rel_emb, att_emb, joint_emb
        
    def _compute_distance(self, final_emb, ent_left, ent_right):
        if self.args.dist == 2:
            return pairwise_distances(final_emb[ent_left], final_emb[ent_right])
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

    def compute_csls_dis(self, emb, ent_left, ent_right):
        emb = F.normalize(emb)
        distance = self._compute_distance(emb, ent_left, ent_right)
        distance = 1 - csls_sim(1 - distance, self.args.csls_k)
        return distance

    def joint_emb_dis_generate(self, emb_list, ent_left, ent_right, only_joint=True):
        distance_list = []
        for emb in emb_list:
            if emb is not None:
                distance = self.compute_csls_dis(emb, ent_left, ent_right)
                distance_list.append(distance)
            else:
                distance_list.append(None)
        if only_joint:
            return distance_list[-1]
        else:
            return distance_list


    def forward(self, batch):
        gph_emb, img_emb, rel_emb, att_emb, joint_emb = self.joint_emb_generate(
            only_joint=False
        )
        loss_dic = dict()
        uni_modal_loss = self.uni_modal_loss(
            gph_emb, rel_emb, att_emb, img_emb, batch
        )
        joint_modal_loss = self.joint_modal_loss(joint_emb, batch)
        loss_all = uni_modal_loss + joint_modal_loss
        loss_dic["uni_modal_loss"] = uni_modal_loss.item()
        loss_dic["joint_modal_loss"] = joint_modal_loss.item()
        loss_dic["loss_all"] = loss_all.item()

        output = {"loss_dic": loss_dic}
        return loss_all, output
