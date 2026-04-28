# Auto-generated script for creating setup.py
file(WRITE "/home/wuzheng/workspace/ge/tests/ge/ut/ge/graph/eager_style_graph_builder/graph_construction_test/es_ut_test_build/python_package/setup.py" "from setuptools import setup, find_packages

setup(
    name='es_ut_test',
    version='1.0.0',
    description='ES Generated API for es_ut_test operators',
    author='Huawei Technologies Co., Ltd.',
    packages=find_packages(),
    python_requires='>=3.7',
    entry_points={
        'ge.es.plugins': [
            'ut_test = es_ut_test:get_module',
        ],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
)
")
message(STATUS "Created setup.py for package 'es_ut_test'")
