/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "minidag/graph.h"
#include "minidag/stream_allocator.h"

class DAGGraphTest : public ::testing::Test {
protected:
    void SetUp() override {
        graph_ = std::make_shared<minidag::DAGGraph>("test_graph");
    }

    std::shared_ptr<minidag::DAGGraph> graph_;
};

TEST_F(DAGGraphTest, CreateGraph) {
    EXPECT_EQ(graph_->GetName(), "test_graph");
    EXPECT_EQ(graph_->GetNodeCount(), 0U);
    EXPECT_EQ(graph_->GetEdgeCount(), 0U);
}

TEST_F(DAGGraphTest, AddNode) {
    auto node = graph_->AddNode("node1", "Add");
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->GetName(), "node1");
    EXPECT_EQ(node->GetType(), "Add");
    EXPECT_EQ(graph_->GetNodeCount(), 1U);
}

TEST_F(DAGGraphTest, AddDuplicateNode) {
    auto node1 = graph_->AddNode("node1", "Add");
    auto node2 = graph_->AddNode("node1", "Mul");
    EXPECT_EQ(node1, node2);
    EXPECT_EQ(graph_->GetNodeCount(), 1U);
}

TEST_F(DAGGraphTest, FindNode) {
    graph_->AddNode("node1", "Add");
    auto node = graph_->FindNode("node1");
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->GetName(), "node1");

    auto not_found = graph_->FindNode("not_exist");
    EXPECT_EQ(not_found, nullptr);
}

TEST_F(DAGGraphTest, RemoveNode) {
    graph_->AddNode("node1", "Add");
    EXPECT_TRUE(graph_->RemoveNode("node1"));
    EXPECT_EQ(graph_->GetNodeCount(), 0U);
    EXPECT_FALSE(graph_->RemoveNode("not_exist"));
}

TEST_F(DAGGraphTest, AddEdge) {
    auto node1 = graph_->AddNode("node1", "Data");
    auto node2 = graph_->AddNode("node2", "Add");

    auto status = graph_->AddEdge(node1, 0, node2, 0);
    EXPECT_EQ(status, minidag::GRAPH_SUCCESS);
    EXPECT_EQ(graph_->GetEdgeCount(), 1U);
}

TEST_F(DAGGraphTest, NodeEdges) {
    auto node1 = graph_->AddNode("node1", "Data");
    auto node2 = graph_->AddNode("node2", "Add");
    auto node3 = graph_->AddNode("node3", "NetOutput");

    graph_->AddEdge(node1, 0, node2, 0);
    graph_->AddEdge(node2, 0, node3, 0);

    EXPECT_EQ(node1->GetOutputCount(), 1U);
    EXPECT_EQ(node2->GetInputCount(), 1U);
    EXPECT_EQ(node2->GetOutputCount(), 1U);
    EXPECT_EQ(node3->GetInputCount(), 1U);
}

TEST_F(DAGGraphTest, StreamId) {
    auto node = graph_->AddNode("node1", "Add");
    EXPECT_EQ(node->GetStreamId(), minidag::INVALID_STREAM_ID);

    node->SetStreamId(0);
    EXPECT_EQ(node->GetStreamId(), 0);

    node->SetStreamId(5);
    EXPECT_EQ(node->GetStreamId(), 5);
}

TEST_F(DAGGraphTest, NodeCost) {
    auto node = graph_->AddNode("node1", "Add");

    minidag::NodeCost cost;
    cost.compute_cycles = 1000;
    cost.memory_usage = 2048;
    node->SetCost(cost);

    const auto &retrieved_cost = node->GetCost();
    EXPECT_EQ(retrieved_cost.compute_cycles, 1000U);
    EXPECT_EQ(retrieved_cost.memory_usage, 2048U);
}

TEST_F(DAGGraphTest, InputOutputNodes) {
    auto input1 = graph_->AddNode("input1", "Data");
    auto input2 = graph_->AddNode("input2", "Data");
    auto output = graph_->AddNode("output", "NetOutput");

    graph_->SetInputNodes({input1, input2});
    graph_->SetOutputNodes({output});

    auto inputs = graph_->GetInputNodes();
    auto outputs = graph_->GetOutputNodes();

    EXPECT_EQ(inputs.size(), 2U);
    EXPECT_EQ(outputs.size(), 1U);
}

TEST_F(DAGGraphTest, TopologicalSort) {
    auto node1 = graph_->AddNode("node1", "Data");
    auto node2 = graph_->AddNode("node2", "Add");
    auto node3 = graph_->AddNode("node3", "NetOutput");

    graph_->AddEdge(node1, 0, node2, 0);
    graph_->AddEdge(node2, 0, node3, 0);

    graph_->TopologicalSort();

    EXPECT_LT(node1->GetTopoId(), node2->GetTopoId());
    EXPECT_LT(node2->GetTopoId(), node3->GetTopoId());
}

class StreamAllocatorTest : public ::testing::Test {
protected:
    void SetUp() override {
        graph_ = std::make_shared<minidag::DAGGraph>("test_graph");

        auto data1 = graph_->AddNode("data1", "Data");
        auto data2 = graph_->AddNode("data2", "Data");
        auto add = graph_->AddNode("add", "Add");
        auto output = graph_->AddNode("output", "NetOutput");

        minidag::NodeCost cost;
        cost.compute_cycles = 500;
        data1->SetCost(cost);

        cost.compute_cycles = 600;
        data2->SetCost(cost);

        cost.compute_cycles = 1000;
        add->SetCost(cost);

        cost.compute_cycles = 200;
        output->SetCost(cost);

        graph_->AddEdge(data1, 0, add, 0);
        graph_->AddEdge(data2, 0, add, 1);
        graph_->AddEdge(add, 0, output, 0);

        graph_->SetInputNodes({data1, data2});
        graph_->SetOutputNodes({output});
    }

    std::shared_ptr<minidag::DAGGraph> graph_;
};

TEST_F(StreamAllocatorTest, ByTopological) {
    minidag::StreamAllocator::ByTopological(*graph_, 2);

    for (auto &node : graph_->GetAllNodes()) {
        EXPECT_GE(node->GetStreamId(), 0);
        EXPECT_LT(node->GetStreamId(), 2);
    }
}

TEST_F(StreamAllocatorTest, ByLoadBalance) {
    minidag::StreamAllocator::ByLoadBalance(*graph_, 2);

    for (auto &node : graph_->GetAllNodes()) {
        EXPECT_GE(node->GetStreamId(), 0);
        EXPECT_LT(node->GetStreamId(), 2);
    }
}

TEST_F(StreamAllocatorTest, ByCostAware) {
    minidag::StreamAllocator::ByCostAware(*graph_, 2);

    for (auto &node : graph_->GetAllNodes()) {
        EXPECT_GE(node->GetStreamId(), 0);
        EXPECT_LT(node->GetStreamId(), 2);
    }
}

TEST_F(StreamAllocatorTest, ApplyCustomFunc) {
    int call_count = 0;
    minidag::StreamAllocator::Apply(*graph_, [&call_count](minidag::DAGGraph &g) {
        call_count++;
        for (auto &node : g.GetAllNodes()) {
            node->SetStreamId(42);
        }
    });

    EXPECT_EQ(call_count, 1);
    for (auto &node : graph_->GetAllNodes()) {
        EXPECT_EQ(node->GetStreamId(), 42);
    }
}

TEST_F(StreamAllocatorTest, ApplyNullFunc) {
    auto node = graph_->FindNode("add");
    node->SetStreamId(-1);

    minidag::StreamAllocator::Apply(*graph_, nullptr);

    EXPECT_EQ(node->GetStreamId(), -1);
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
