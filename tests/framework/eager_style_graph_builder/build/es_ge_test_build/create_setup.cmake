# Auto-generated script for creating setup.py
file(WRITE "/home/gengc/code/open_source/ge_1226_open_source/tests/framework/eager_style_graph_builder/build/es_ge_test_build/python_package/setup.py" "from setuptools import setup, find_packages

setup(
    name='es_ge_test',
    version='1.0.0',
    description='ES Generated API for es_ge_test operators',
    author='Huawei Technologies Co., Ltd.',
    packages=find_packages(),
    python_requires='>=3.7',
    entry_points={
        'ge.es.plugins': [
            'ge_test = es_ge_test:get_module',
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
message(STATUS "Created setup.py for package 'es_ge_test'")
