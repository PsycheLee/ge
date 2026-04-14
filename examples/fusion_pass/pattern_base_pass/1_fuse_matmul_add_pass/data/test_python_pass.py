from ge.passes import FusionBasePass, register_fusion_pass,  PassStage
from ge.passes.ge_pass_native import PassContext

@register_fusion_pass(name="TestPass", stage=PassStage.AFTER_INFER_SHAPE)
class TestPass(FusionBasePass):
    def run(self, graph, context):
        # 打印context，并设置pass_name
        print("--------PassContext as follow--------")
        print(context)
        context.set_pass_name("halo, i'm testpass")
        print(context.get_pass_name())
        print("-------------------------------------")
        # 打印graph，并设置属性
        print("-----------Graph as follow-----------")
        print(graph)
        graph.set_attr("test_attr", "a test attr")
        print(graph.get_attr("test_attr"))
        print("-------------------------------------")
        return True
